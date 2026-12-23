"""Build and start the round-4 chain on a rented box (vast/round4_chain.sh, collection.sh).

    python -m deep.jobs.vast.launch [--dry] [--data-only]

Reads its inputs from environment variables (as the param/ sbatch scripts do), finds the
box's GPUs (``nvidia-smi``) and cores (CPU affinity), writes ``launch.json`` (code revision,
machine, effective command) into OUT and then runs ``python -m deep.jobs.round4_chain``. No
sbatch: the deadline is END_S, set by the instance's cost guard (setup_instance.sh).

Required: OUT ROUND4_VALUES GAIT_FAMILY ROUND3_DATA (comma list) END_S, and for training also
RUNS_PER_GPU (from the phase-0 probe). Optional: PACK SPLIT RESCORE_RUNS (space list) RESCORE_PRIOR
OLD_RUNS OLD_DATA_C3=1 CONFIG_OVERRIDES COLLECT_PLAN COLLECT_CORES NEVER_HELDOUT ROUND3_LABEL_FIX
SPEED_PROBE REFERENCE_UPDATES (probe: overrides reference_updates in ROUND4_VALUES).
"""

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
REQUIRED = ("OUT", "ROUND4_VALUES", "GAIT_FAMILY", "ROUND3_DATA", "END_S")
SIDE_GPU_CORES = 4  # as param/s2_round4.sbatch: the re-scoring gets the last 4 job cores
MIB_PER_GIB = 1024.0
Runner = Callable[[list[str]], str]


@dataclass(frozen=True)
class Machine:
    """What the box offers: GPU count, smallest GPU memory (GiB) and the usable core ids."""

    gpu_count: int
    gpu_memory_gb: float
    core_ids: tuple[int, ...]


@dataclass(frozen=True)
class ChainInputs:
    """The chain's inputs from the environment (see the module docstring)."""

    out: Path
    round4_values: dict
    gait_family: Path
    round3_data: tuple[str, ...]
    end_s: float
    runs_per_gpu: int | None = None
    pack: str = ""
    split: str = ""
    rescore_runs: tuple[str, ...] = ()
    rescore_prior: str = ""
    old_runs: str = ""
    is_c3_enabled: bool = False
    config_overrides: str = ""
    collect_plan: str = ""
    collect_cores: int = 0
    never_heldout: tuple[str, ...] = ()
    label_fix: str = ""
    speed_probe: str = "off"


def _shell_output(command: list[str]) -> str:
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout


def discover_machine(runner: Runner = _shell_output) -> Machine:
    """Count the GPUs (``nvidia-smi -L``) and read their memory; no GPU tool = a CPU box."""
    cores = tuple(sorted(os.sched_getaffinity(0)))
    try:
        listing = runner(["nvidia-smi", "-L"])
        memory = runner(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"])
    except (OSError, subprocess.CalledProcessError):
        return Machine(0, 0.0, cores)
    gpu_count = sum(line.startswith("GPU ") for line in listing.splitlines())
    memory_mib = [float(value) for value in memory.split() if value.strip()]
    return Machine(gpu_count, min(memory_mib, default=0.0) / MIB_PER_GIB, cores)


def inputs_from_environment(environment: Mapping[str, str], *, is_data_only: bool) -> ChainInputs:
    """Return the chain inputs; raise naming every missing required variable."""
    required = REQUIRED + (() if is_data_only else ("RUNS_PER_GPU",))
    missing = [name for name in required if not environment.get(name)]
    if is_data_only and not environment.get("COLLECT_PLAN"):
        missing.append("COLLECT_PLAN")
    if missing:
        raise KeyError(f"set {', '.join(missing)}")
    values = json.loads(environment["ROUND4_VALUES"])
    if environment.get("REFERENCE_UPDATES"):
        values["reference_updates"] = int(environment["REFERENCE_UPDATES"])
    return ChainInputs(
        out=Path(environment["OUT"]),
        round4_values=values,
        gait_family=Path(environment["GAIT_FAMILY"]),
        round3_data=tuple(environment["ROUND3_DATA"].split(",")),
        end_s=float(environment["END_S"]),
        runs_per_gpu=int(environment["RUNS_PER_GPU"]) if environment.get("RUNS_PER_GPU") else None,
        pack=environment.get("PACK", ""),
        split=environment.get("SPLIT", ""),
        rescore_runs=tuple(environment.get("RESCORE_RUNS", "").split()),
        rescore_prior=environment.get("RESCORE_PRIOR", ""),
        old_runs=environment.get("OLD_RUNS", ""),
        is_c3_enabled=environment.get("OLD_DATA_C3") == "1",
        config_overrides=environment.get("CONFIG_OVERRIDES", ""),
        collect_plan=environment.get("COLLECT_PLAN", ""),
        collect_cores=int(environment.get("COLLECT_CORES") or 0),
        never_heldout=tuple(environment.get("NEVER_HELDOUT", "").split()),
        label_fix=environment.get("ROUND3_LABEL_FIX", ""),
        speed_probe=environment.get("SPEED_PROBE", "off"),
    )


def _core_list(core_ids: tuple[int, ...]) -> str:
    return ",".join(str(core) for core in core_ids)


def _job_arguments(inputs: ChainInputs, machine: Machine, *, is_old: bool) -> list[str]:
    devices = ",".join(f"cuda:{index}" for index in range(machine.gpu_count))
    arguments = ["--runs-per-gpu", str(inputs.runs_per_gpu)]
    arguments += ["--gpu-memory-gb", f"{machine.gpu_memory_gb:.1f}"]
    arguments += ["--speed-probe", inputs.speed_probe, "--devices", devices]
    if is_old:
        arguments += ["--data-generation", "old", "--unmeasured-admission", "one_per_gpu"]
        arguments += ["--measure-after-updates", "300"]  # user, 1 Dec (as the sbatch script)
        if inputs.is_c3_enabled:
            arguments.append("--old-data-c3")
        if inputs.old_runs:
            arguments += ["--runs", inputs.old_runs]
    if inputs.config_overrides:
        arguments += ["--config-overrides", inputs.config_overrides]
    return arguments


def _collection_arguments(inputs: ChainInputs, collect_ids: tuple[int, ...]) -> list[str]:
    if not inputs.collect_plan:
        return []
    arguments = ["--controlled-collection", "--collect-plan", inputs.collect_plan]
    arguments += ["--collect-cores", _core_list(collect_ids)]
    return arguments + ["--collect-workers", str(len(collect_ids))]


def chain_command(
    python: str, inputs: ChainInputs, machine: Machine, *, is_data_only: bool
) -> list[str]:
    """Return the ``deep.jobs.round4_chain`` command that uses every GPU and core of the box."""
    cores = machine.core_ids
    if is_data_only:
        job_ids = collect_ids = cores  # the packs run before and after the collection
    else:
        if machine.gpu_count == 0:
            raise ValueError("training needs GPUs; use --data-only on a CPU box")
        if inputs.collect_cores >= len(cores) - SIDE_GPU_CORES:
            raise ValueError(f"COLLECT_CORES {inputs.collect_cores} leaves too few job cores")
        split_at = len(cores) - inputs.collect_cores
        job_ids, collect_ids = cores[:split_at], cores[split_at:]
    command = [python, "-m", "deep.jobs.round4_chain", "--out", str(inputs.out)]
    command += ["--gait-family", str(inputs.gait_family)]
    command += ["--round4-values", json.dumps(inputs.round4_values)]
    command += ["--old-dirs", *inputs.round3_data, "--walltime-end-s", f"{inputs.end_s:.0f}"]
    command += ["--job-cores", _core_list(job_ids)]
    if inputs.split:
        command += ["--source-split", inputs.split]
    if inputs.never_heldout:
        command += ["--never-heldout", *inputs.never_heldout]
    if inputs.label_fix:
        command += ["--old-label-fix", inputs.label_fix]
    command += _collection_arguments(inputs, collect_ids)
    if is_data_only:
        return [*command, "--data-only"]
    command += ["--old-job-args", json.dumps(_job_arguments(inputs, machine, is_old=True))]
    command += ["--new-job-args", json.dumps(_job_arguments(inputs, machine, is_old=False))]
    if inputs.rescore_runs:
        if not (inputs.pack and inputs.split):
            raise ValueError("RESCORE_RUNS needs PACK and SPLIT (the round-3 pack + split)")
        command += ["--rescore-runs", *inputs.rescore_runs, "--rescore-pack", inputs.pack]
        command += ["--rescore-split", inputs.split, "--rescore-device", "cuda:0"]
        command += ["--rescore-cores", _core_list(job_ids[-SIDE_GPU_CORES:])]
        if inputs.rescore_prior:
            command += ["--rescore-prior", inputs.rescore_prior]
    return command


def code_revision(runner: Runner = _shell_output) -> dict[str, str]:
    """Return the commit and the local diff summary of the checkout (reproducibility)."""
    try:
        commit = runner(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"]).strip()
        status = runner(["git", "-C", str(REPO_ROOT), "status", "--short"])
    except (OSError, subprocess.CalledProcessError):
        commit_file = REPO_ROOT / "COMMIT"
        commit = commit_file.read_text().strip() if commit_file.is_file() else "unknown"
        status = "unknown"
    return {"commit": commit, "status_short": status}


def main(argv: list[str] | None = None) -> int:
    """Log revision, machine and command into OUT/launch.json, then run (or print) the chain."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry", action="store_true", help="print the command only")
    parser.add_argument("--data-only", action="store_true", help="collect -> pack -> split")
    arguments = parser.parse_args(argv)
    try:
        inputs = inputs_from_environment(os.environ, is_data_only=arguments.data_only)
        machine = discover_machine()
        command = chain_command(sys.executable, inputs, machine, is_data_only=arguments.data_only)
    except (KeyError, ValueError) as error:
        parser.error(str(error))
    record = {
        "revision": code_revision(),
        "machine": asdict(machine),
        "inputs": {
            **asdict(inputs),
            "out": str(inputs.out),
            "gait_family": str(inputs.gait_family),
        },
        "command": command,
    }
    print(json.dumps(record, indent=1))
    if arguments.dry:
        return 0
    inputs.out.mkdir(parents=True, exist_ok=True)
    (inputs.out / "launch.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    return subprocess.call(command)


if __name__ == "__main__":
    raise SystemExit(main())

"""vast presets, the chain launch command and the vast/ launchers in DRY_RUN (CPU, no network)."""

import contextlib
import io
import json
import os
import subprocess
import sys
import time
from dataclasses import MISSING, fields
from pathlib import Path

from deep.jobs.vast.__main__ import main as vast_main
from deep.jobs.vast.launch import Machine, chain_command, discover_machine, inputs_from_environment
from deep.jobs.vast.plan import plan_steps
from deep.jobs.vast.presets import (
    PRESETS,
    CostLimits,
    RunSource,
    job_from_preset,
    with_gpus,
)
from tests.s3 import run_checks

REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE = RunSource("probe0", "git@github.com:example/deep.git", "0" * 40, "a/data", "a/relay")
ENVIRONMENT = {
    "OUT": "/workspace/results/round4_chain",
    "ROUND4_VALUES": json.dumps({"event_tick_weight": 3.0, "heldout_driver_2": "x"}),
    "GAIT_FAMILY": "/data/family.json",
    "ROUND3_DATA": "/data/c1,/data/c2",
    "END_S": "2000000000",
    "RUNS_PER_GPU": "2",
}
MACHINE = Machine(4, 31.5, tuple(range(16)))


def test_presets_cap_price_and_need_limits(output: Path) -> None:
    assert set(PRESETS) == {"probe", "box_a", "box_b", "cpu_collect", "cpu_s3"}
    assert all(field.default is MISSING for field in fields(CostLimits))
    job = job_from_preset(PRESETS["box_a"], CostLimits(2.5, 30.0, False), SOURCE)
    assert "dph_total<=2.5" in job.offer_query and "gpu_name in [RTX_5090]" in job.offer_query
    assert "num_gpus>=4" in job.offer_query and "cpu_ram>=256" in job.offer_query
    assert job.offer_type == "on-demand" and job.max_hours == 30.0 and job.torch_cuda == "auto"
    cpu = job_from_preset(PRESETS["cpu_s3"], CostLimits(1.0, 10.0, False), SOURCE)
    assert "gpu_name" not in cpu.offer_query and "cpu_cores_effective>=64" in cpu.offer_query
    assert "vast/s3_job_c.sh" in cpu.run_command and cpu.torch_cuda == ""
    h100 = with_gpus(PRESETS["box_b"], ("H100_SXM",))
    assert "gpu_name in [H100_SXM]" in h100.offer.query(3.0)


def test_interruptible_only_when_resumable(output: Path) -> None:
    resumable = job_from_preset(PRESETS["box_a"], CostLimits(2.0, 5.0, True), SOURCE)
    assert resumable.offer_type == "bid"
    steps = plan_steps(resumable, output, (11, 22), "1 host")
    create = next(step for step in steps if step.phase == "create").arguments
    assert create[create.index("--bid_price") + 1] == "2"
    assert "--onstart-cmd" in create
    find = next(step for step in steps if step.phase == "find").arguments
    assert find[find.index("--type") + 1] == "bid" and find[-2:] == ("-o", "dph_total")
    for name in ("probe", "box_b", "cpu_s3"):
        try:
            job_from_preset(PRESETS[name], CostLimits(2.0, 5.0, True), SOURCE)
        except ValueError as error:
            assert "cannot resume" in str(error)
        else:
            raise AssertionError(f"{name} accepted an interruptible offer")


def test_preset_cli_requires_limits(output: Path) -> None:
    source = output / "source.json"
    source.write_text(json.dumps(vars(SOURCE)))
    base = ["--preset", "probe", "--source", str(source), "--phase", "find"]
    with contextlib.redirect_stderr(io.StringIO()):
        try:
            vast_main(base)
        except SystemExit as error:
            assert error.code == 2
        else:
            raise AssertionError("a preset without cost limits was accepted")
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        vast_main([*base, "--max-dollars-per-hour", "0.6", "--max-hours", "1.25"])
    assert "dph_total<=0.6" in printed.getvalue() and "DRY RUN: vastai search" in printed.getvalue()


def test_chain_command_uses_the_whole_box(output: Path) -> None:
    inputs = inputs_from_environment(
        {**ENVIRONMENT, "RESCORE_RUNS": "r/N1_s0 r/N2_s0", "PACK": "p", "SPLIT": "s"},
        is_data_only=False,
    )
    command = chain_command("py", inputs, MACHINE, is_data_only=False)
    assert command[command.index("--job-cores") + 1] == ",".join(map(str, range(16)))
    assert command[command.index("--rescore-cores") + 1] == "12,13,14,15"
    assert command[command.index("--walltime-end-s") + 1] == "2000000000"
    old = json.loads(command[command.index("--old-job-args") + 1])
    assert old[old.index("--devices") + 1] == "cuda:0,cuda:1,cuda:2,cuda:3"
    assert old[old.index("--gpu-memory-gb") + 1] == "31.5"
    assert old[old.index("--data-generation") + 1] == "old"
    assert command[command.index("--old-dirs") + 1 : command.index("--walltime-end-s")] == [
        "/data/c1",
        "/data/c2",
    ]


def test_chain_inputs_and_data_only(output: Path) -> None:
    try:
        inputs_from_environment({"OUT": "o"}, is_data_only=False)
    except KeyError as error:
        assert "ROUND4_VALUES" in str(error) and "RUNS_PER_GPU" in str(error)
    else:
        raise AssertionError("missing inputs accepted")
    probe = inputs_from_environment({**ENVIRONMENT, "REFERENCE_UPDATES": "300"}, is_data_only=False)
    assert probe.round4_values["reference_updates"] == 300
    data_environment = {**ENVIRONMENT, "COLLECT_PLAN": "plan.txt"}
    data_environment.pop("RUNS_PER_GPU")
    inputs = inputs_from_environment(data_environment, is_data_only=True)
    command = chain_command("py", inputs, Machine(0, 0.0, (0, 1, 2)), is_data_only=True)
    assert command[-1] == "--data-only" and "--old-job-args" not in command
    assert command[command.index("--collect-workers") + 1] == "3"
    try:
        chain_command("py", inputs, Machine(0, 0.0, (0, 1)), is_data_only=False)
    except ValueError as error:
        assert "needs GPUs" in str(error)
    else:
        raise AssertionError("training planned on a CPU box")


def test_discover_machine(output: Path) -> None:
    answers = {
        "-L": "GPU 0: RTX 5090 (UUID: a)\nGPU 1: RTX 5090 (UUID: b)\n",
        "--query-gpu=memory.total": "32607\n32607\n",
    }
    machine = discover_machine(lambda command: answers[command[1]])
    assert machine.gpu_count == 2 and abs(machine.gpu_memory_gb - 31.84) < 0.01

    def no_gpu(command: list[str]) -> str:
        raise FileNotFoundError(command[0])

    assert discover_machine(no_gpu).gpu_count == 0


def _fake_tools(output: Path, gpu_count: int, compute_capability: str) -> dict[str, str]:
    fake_bin = output / "bin"
    fake_bin.mkdir(exist_ok=True)
    listing = "".join(f"GPU {index}: RTX 5090\\n" for index in range(gpu_count))
    smi = (
        'case "$*" in *compute_cap*) echo ' + compute_capability + ";;"
        " *memory.total*) for i in $(seq " + str(gpu_count) + "); do echo 32607; done;;"
        ' -L) printf "' + listing + '";; esac'
    )
    for name, body in {"nvidia-smi": smi, "nproc": "echo 10", "hostname": "echo box"}.items():
        (fake_bin / name).write_text(f"#!/bin/sh\n{body}\n")
        (fake_bin / name).chmod(0o755)
    return {
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "HOME": str(output),
        "DRY_RUN": "1",
        "RESULTS": str(output / "results"),
        "END_S": str(int(time.time()) + 3600),
        "PY": sys.executable,
        "PYTHONPATH": str(REPO_ROOT),
    }


def _launcher(name: str, environment: dict[str, str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(REPO_ROOT / "vast" / name)],
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_install_torch_picks_the_build(output: Path) -> None:
    blackwell = {**_fake_tools(output, 1, "12.0"), "TORCH_CUDA": "auto"}
    result = subprocess.run(
        ["bash", str(REPO_ROOT / "vast/install_torch.sh"), str(output)],
        env=blackwell,
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    assert "whl/cu128" in result.stdout and "torch==2.13.0" in result.stdout
    hopper = {**_fake_tools(output, 1, "9.0"), "TORCH_CUDA": "auto"}
    result = subprocess.run(
        ["bash", str(REPO_ROOT / "vast/install_torch.sh"), str(output)],
        env=hopper,
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    assert "uv pip install" not in result.stdout, result.stdout
    pin = 'torch==2.13.0"'
    assert pin in (REPO_ROOT / "pyproject.toml").read_text()
    assert pin in (REPO_ROOT / "envs/s4/pyproject.toml").read_text()


def test_round4_launcher_dry(output: Path) -> None:
    environment = {**_fake_tools(output, 4, "12.0"), **ENVIRONMENT, "MPS": "off"}
    environment["OUT"] = str(output / "results" / "chain")
    result = _launcher("round4_chain.sh", environment)
    assert result.returncode == 0, result.stdout + result.stderr
    record = json.loads(result.stdout[result.stdout.index("\n{\n") :])
    assert record["machine"]["gpu_count"] == 4
    assert (output / "results" / "chain" / "revision.txt").is_file()
    assert "end_s" in (output / "results" / "chain" / "revision.txt").read_text()


def test_s4_smoke_launcher_dry(output: Path) -> None:
    environment = _fake_tools(output, 2, "12.0")
    missing = _launcher("s4_smoke.sh", environment)
    assert missing.returncode != 0 and "ROBOT_XML" in missing.stderr
    environment.update(
        ROBOT_XML="/data/robot.xml",
        DEFAULT_JOINT_POSITIONS=",".join(["0"] * 16),
        SELF_CLEARANCE_MARGIN_M="0.0",
        LEG_ACTION_BOUND="1.0",
        CONTACTS_PER_ROBOT="256",
        CONSTRAINTS_PER_ROBOT="1024",
    )
    result = _launcher("s4_smoke.sh", environment)
    assert result.returncode == 0, result.stdout + result.stderr
    lines = [line for line in result.stdout.splitlines() if "deep.s4.smoke" in line]
    assert len(lines) == 4
    assert sum("CUDA_VISIBLE_DEVICES=1" in line for line in lines) == 2
    assert all("--steps 200" in line and "timeout 300" in line for line in lines)


def test_s3_launcher_dry(output: Path) -> None:
    environment = {
        **_fake_tools(output, 0, ""),
        "POLICIES": "/data/policies",
        "SCRIPTS": "/data/scripts",
        "S3_FLAGS": "--preset job_c",
    }
    result = _launcher("s3_job_c.sh", environment)
    assert result.returncode == 0, result.stdout + result.stderr
    runs = [line for line in result.stdout.splitlines() if "deep.jobs.s3_tests" in line]
    assert len(runs) == 2 and all("--workers 8 " in line for line in runs)
    assert all("--preset job_c" in line for line in runs) and "--pilot" in runs[0]


def test_probe_steps_have_limits(output: Path) -> None:
    result = _launcher("probe.sh", _fake_tools(output, 1, "12.0"))
    assert result.returncode == 0, result.stdout + result.stderr
    probe_dir = output / "results" / "probe"
    lines = [
        (probe_dir / f"{step}.log").read_text().splitlines()[0]
        for step in ("tests", "s4_smoke", "s2_probe")
    ]
    limits = [int(line.split("timeout ")[1].split()[0]) for line in lines if "timeout " in line]
    assert len(limits) == 3 and sum(limits) < 3600, limits
    probe = next(line for line in lines if "round4_chain.sh" in line)
    assert "REFERENCE_UPDATES=300" in probe and "OLD_RUNS=r4o_N1_s0" in probe
    assert any("STEPS=200" in line for line in lines)


def run(output_dir: Path) -> list[tuple[str, str, str]]:
    """Run the preset and launcher checks."""
    return run_checks(output_dir, globals())

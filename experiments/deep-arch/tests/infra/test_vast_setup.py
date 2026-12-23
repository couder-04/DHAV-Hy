"""The vast setup script's cost guard on CPU with fake git / uv / rsync / vastai (no network).

Checks: results are pushed and the instance destroyed after a failed run; a failed results push
only stops the instance; the work is stopped at max_hours minus the grace; the watchdog destroys
at max_hours even when the script hangs; a finished job never runs again; no instance id = no
start; a job without cost limits is refused.
"""

import os
import subprocess
import time
from dataclasses import asdict, replace
from pathlib import Path

from deep.jobs.vast.plan import VastJob, stage
from tests.infra.test_relay_and_vast import _job
from tests.s3 import run_checks

RSYNC = (
    'shift; if [ "$1" = --delete ]; then shift; fi; '
    'if [ -d "$1" ]; then mkdir -p "$2"; cp -a "$1/." "$2"; else cp "$1" "$2"; fi'
)


def _fake_bin(output: Path, uv_body: str, calls: Path) -> Path:
    fake_bin = output / "bin"
    fake_bin.mkdir(exist_ok=True)
    commands = {
        "git": 'if [ "$1" = clone ]; then mkdir -p "$3"; fi',
        "uv": uv_body,
        "rsync": RSYNC,
        "fake_vastai": f'echo "$*" >> {calls}',
    }
    for executable, body in commands.items():
        path = fake_bin / executable
        path.write_text(f"#!/bin/sh\n{body}\n")
        path.chmod(0o755)
    return fake_bin


def _run_setup(
    output: Path, job: VastJob, *, uv_body: str = "exit 0", markers: tuple[str, ...] = ()
) -> tuple[subprocess.CompletedProcess, Path]:
    """Stage and run setup_instance.sh with fakes; return the result and the vastai call log."""
    work = output / "workspace"
    staging = work / "pulsar_setup"
    stage(job, staging, None if "no_instance" in markers else 456)
    script = staging / "setup_instance.sh"
    script.write_text(script.read_text().replace("WORK=/workspace", f"WORK={work}"))
    secrets = work / "pulsar_secrets"
    secrets.mkdir(exist_ok=True)
    (secrets / "kaggle.json").touch()
    (secrets / "vast_api_key").touch()
    for marker in markers:
        if marker != "no_instance":
            (work / marker).touch()
    calls = output / "vastai_calls.txt"
    fake_bin = _fake_bin(output, uv_body, calls)
    result = subprocess.run(
        ["bash", str(script)],
        env={
            "PATH": f"{fake_bin}:{os.environ['PATH']}",
            "HOME": str(output),
            "DRY_RUN": "0",
            "VASTAI": "fake_vastai",
        },
        text=True,
        capture_output=True,
        timeout=40,
        check=False,
    )
    return result, calls


def _with(**changes: object) -> VastJob:
    return replace(_job(), checkpoint_source_dir="checkpoints", **changes)


def test_failed_run_pushes_results_then_destroys(output: Path) -> None:
    job = _with(
        run_command="mkdir checkpoints; touch checkpoints/final.pt; echo run-error; exit 17"
    )
    result, calls = _run_setup(output, job)
    work = output / "workspace"
    assert result.returncode == 17, result.stdout + result.stderr
    assert (work / "relay/checkpoints/final.pt").is_file()
    assert (work / "relay/results/run.log").read_text().strip() == "run-error"
    assert calls.read_text().splitlines()[0] == "destroy instance 456"
    assert (work / "JOB_FINISHED").is_file()


def test_failed_results_push_only_stops(output: Path) -> None:
    push_fails = 'case "$*" in *push*) exit 3;; esac; exit 0'
    result, calls = _run_setup(output, _with(run_command="true"), uv_body=push_fails)
    assert result.returncode == 3, result.stdout + result.stderr
    assert calls.read_text().strip() == "stop instance 456"


def test_work_stops_at_deadline(output: Path) -> None:
    # 0.001 h = 3.6 s of life, 2 s of it kept for the results: the work gets about 1.6 s.
    job = _with(run_command="sleep 30", max_hours=0.001, results_grace_s=2)
    started_s = time.monotonic()
    result, calls = _run_setup(output, job)
    assert time.monotonic() - started_s < 20, "the work was not stopped at the deadline"
    assert "work deadline reached" in result.stdout, result.stdout
    assert result.returncode != 0
    assert calls.read_text().splitlines()[0] == "destroy instance 456"


def test_watchdog_destroys_a_hung_script(output: Path) -> None:
    # The results push hangs past max_hours: the watchdog still destroys the instance.
    hang_on_push = 'case "$*" in *push*) sleep 8;; esac; exit 0'
    job = _with(run_command="true", max_hours=0.001, results_grace_s=2)
    _, calls = _run_setup(output, job, uv_body=hang_on_push)
    assert calls.read_text().splitlines()[0] == "destroy instance 456"
    watchdog_log = (output / "workspace" / "watchdog.log").read_text()
    assert "max_hours reached" in watchdog_log


def test_finished_job_never_runs_again(output: Path) -> None:
    result, calls = _run_setup(output, _with(run_command="exit 9"), markers=("JOB_FINISHED",))
    assert result.returncode == 0 and "already finished" in result.stdout
    assert not calls.exists()


def test_no_instance_id_refuses_to_start(output: Path) -> None:
    result, calls = _run_setup(output, _with(run_command="true"), markers=("no_instance",))
    assert result.returncode == 1 and "refusing to start" in result.stderr
    assert not calls.exists() and not (output / "workspace" / "deep").exists()


def test_job_requires_cost_limits(output: Path) -> None:
    fields = asdict(_job())
    for name in ("max_hours", "max_dollars_per_hour"):
        try:
            VastJob(**{key: value for key, value in fields.items() if key != name})
        except TypeError:
            pass
        else:
            raise AssertionError(f"{name} must be required")
    for bad in ({"max_hours": 0.2, "results_grace_s": 900}, {"max_dollars_per_hour": 0}):
        try:
            VastJob(**{**fields, **bad})
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted {bad}")


def run(output_dir: Path) -> list[tuple[str, str, str]]:
    """Run the cost guard checks."""
    return run_checks(output_dir, globals())

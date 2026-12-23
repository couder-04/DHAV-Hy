"""garuda round-4 collection and S3 job C PBS scripts with a fake udocker and qstat (CPU only).

Checks that both are sized by NCPUS (no hard-coded 128), take the deadline from the PBS
walltime and hand the chain (--data-only, the collection plan) or the job C preset to the
container.
"""

import json
import os
import subprocess
import time
from pathlib import Path

from tests.s3 import run_checks

REPO_ROOT = Path(__file__).resolve().parents[2]
FAKE_UDOCKER = """#!/bin/bash
# "run --nobanner s2py test -f ..." succeeds; the main run records its options and script.
if [[ "$*" == *"test -f"* ]]; then exit 0; fi
printf '%s\\n' "$@" > "$CALLS/udocker_args.txt"
cat > "$CALLS/udocker_stdin.txt"
"""


def _run_pbs(output: Path, script: str, extra: dict[str, str]) -> subprocess.CompletedProcess:
    root = output / "root"
    udocker = root / "udocker-1.3.17" / "udocker" / "udocker"
    udocker.parent.mkdir(parents=True)
    udocker.write_text(FAKE_UDOCKER)
    udocker.chmod(0o755)
    (root / "pulsar_design" / "deep").mkdir(parents=True)
    (root / "pulsar_design" / "garuda").mkdir()
    (root / "pulsar_design" / "deep" / "x.py").write_text("x = 1\n")
    fake_bin = output / "bin"
    fake_bin.mkdir()
    qstat = fake_bin / "qstat"
    qstat.write_text("#!/bin/sh\necho '    Resource_List.walltime = 02:00:00'\n")
    qstat.chmod(0o755)
    environment = {
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "HOME": str(output),
        "PULSAR_ROOT": str(root),
        "PBS_JOBID": "4242.garuda",
        "NCPUS": "28",
        "CALLS": str(output),
        **extra,
    }
    return subprocess.run(
        ["bash", str(REPO_ROOT / "garuda" / script)],
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def _options(output: Path) -> dict[str, str]:
    lines = (output / "udocker_args.txt").read_text().splitlines()
    return dict(lines[index + 1].split("=", 1) for index, line in enumerate(lines) if line == "-e")


def test_round4_collect_sized_by_ncpus(output: Path) -> None:
    started_s = time.time()
    result = _run_pbs(
        output,
        "round4_collect.pbs",
        {
            "ROUND4_VALUES": '{"event_tick_weight": 3.0, "heldout_driver_2": "x"}',
            "ROUND3_DATA": "/work/c1,/work/c2",
            "COLLECT_PLAN": "/work/plan.txt",
            "GAIT_FAMILY": "/work/family.json",
            "RUN_NAME": "r4_test",
        },
    )
    assert result.returncode == 0, result.stdout + result.stderr
    options = _options(output)
    assert options["WORKERS"] == "28" and options["RUN"] == "r4_test"
    assert abs(int(options["END_S"]) - (started_s + 7200)) < 30
    script = (output / "udocker_stdin.txt").read_text()
    assert "--data-only" in script and '--collect-workers "$WORKERS"' in script
    assert "--controlled-collection" in script and "128" not in script


def test_round4_collect_requires_inputs(output: Path) -> None:
    result = _run_pbs(output, "round4_collect.pbs", {})
    assert result.returncode != 0 and "ROUND4_VALUES" in result.stderr


def test_s3_job_c_sized_by_ncpus(output: Path) -> None:
    result = _run_pbs(output, "s3_job_c.pbs", {"RUN_NAME": "s3c"})
    assert result.returncode == 0, result.stdout + result.stderr
    options = _options(output)
    assert options["WORKERS"] == "26" and options["PRESET"] == "job_c_2026_11_30"
    script = (output / "udocker_stdin.txt").read_text()
    assert '--preset "$PRESET"' in script and "--pilot" in script
    job_dir = output / "root" / "s3_runs" / "s3c" / "jobs" / "4242"
    assert (job_dir / "CODE_HASH").is_file() and (job_dir / "nodes").is_file()
    assert "ncpus=128" not in (REPO_ROOT / "garuda" / "s3_job_c.pbs").read_text()
    assert options["MANIFEST"] == "deep/s3/policies_job_c.json"
    assert '--manifest "$MANIFEST"' in script


def test_job_c_manifest_is_v6_plus_c787840(output: Path) -> None:
    del output  # no files written
    base = json.loads((REPO_ROOT / "deep" / "s3" / "policies.json").read_text())["drivers"]
    job_c = json.loads((REPO_ROOT / "deep" / "s3" / "policies_job_c.json").read_text())["drivers"]
    assert job_c[: len(base)] == base and len(job_c) == len(base) + 1
    assert job_c[-1]["name"] == "dark_c787840"
    assert job_c[-1]["commit"].startswith("c787840")
    job_b = json.loads((REPO_ROOT / "deep" / "s3" / "policies_c787840.json").read_text())["drivers"]
    assert job_b == job_c[-1:]


def run(output_dir: Path) -> list[tuple[str, str, str]]:
    """Run the garuda script checks."""
    return run_checks(output_dir, globals())

"""Run the param_iuac S3 batch script with a fake scheduler and a fake S3 job (no simulator)."""

import json
import os
import subprocess
import sys
from pathlib import Path

from deep.jobs.s3_tests.policy_source import verify_export
from tests.s3 import run_checks

REPO = Path(__file__).resolve().parents[2]
SBATCH = REPO / "param/s3_tests.sbatch"
ENTRY = {"name": "driver_a", "repo": "org/policies", "commit": "2" * 40, "path": "export"}


def _executable(path: Path, text: str) -> None:
    path.write_text("#!/bin/bash\nset -euo pipefail\n" + text, encoding="utf-8")
    path.chmod(0o755)


def _fixture(output: Path) -> tuple[dict[str, str], Path]:
    """Build a cluster export with an extra COMMIT file, its SOURCE.json, and fake tools."""
    cluster_export = output / "cluster/driver_a"
    cluster_export.mkdir(parents=True)
    (cluster_export / "deploy.yaml").write_text("twist_command: {}\n", encoding="utf-8")
    (cluster_export / "final.pt").write_bytes(b"weights")
    clean_export = output / "clean"
    clean_export.mkdir()
    for file_name in ("deploy.yaml", "final.pt"):
        (clean_export / file_name).write_bytes((cluster_export / file_name).read_bytes())
    (cluster_export / "COMMIT").write_text("cluster stamp\n", encoding="utf-8")
    subprocess.run(
        [
            sys.executable,
            str(REPO / "deep/jobs/s3_tests/policy_source.py"),
            "write",
            str(clean_export),
            *ENTRY.values(),
        ],
        check=True,
    )
    policies = output / "robot/robot_s3_policies"
    (policies / "sources").mkdir(parents=True)
    (policies / "sources/driver_a.json").write_bytes((clean_export / "SOURCE.json").read_bytes())
    sources = output / "policy_sources.txt"
    sources.write_text(f"# name directory\ndriver_a {cluster_export}\n", encoding="utf-8")
    tools = output / "bin"
    tools.mkdir()
    _executable(tools / "squeue", "echo 11:59:00\n")
    calls = output / "calls.txt"
    _executable(
        tools / "fake_python",
        f"""if [[ "$1" != -m ]]; then exec {sys.executable} "$@"; fi
echo "$*" >> {calls}
out=""; previous=""
for argument in "$@"; do [[ "$previous" == --out ]] && out=$argument; previous=$argument; done
mkdir -p "$out"
echo '{{"status": "pass", "exceptions": 0, "episodes_per_minute": 92.0}}' > "$out/pilot_report.json"
""",
    )
    code = output / "code"
    (code / "deep").mkdir(parents=True)
    (code / "deep/module.py").write_text("VALUE = 1\n", encoding="utf-8")
    environment = os.environ | {
        "PATH": f"{tools}:{os.environ['PATH']}",
        "SLURM_JOB_ID": "777",
        "SRC": str(code),
        "POLICIES": str(policies),
        "POLICY_SOURCES": str(sources),
        "RUN_NAME": "s3_test",
        "ROBOT_ROOT": str(output / "robot"),
        "PY": str(tools / "fake_python"),
        "SCRIPTS": str(output / "scripts"),
        "WORKERS": "46",
    }
    return environment, calls


def test_param_sbatch_copies_listed_files_and_runs_pilot_then_full(output: Path) -> None:
    environment, calls = _fixture(output)
    result = subprocess.run(
        ["bash", str(SBATCH)], check=False, env=environment, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr
    copied = Path(environment["POLICIES"]) / "driver_a.param"
    assert sorted(path.name for path in copied.iterdir()) == [
        "SOURCE.json",
        "deploy.yaml",
        "final.pt",
    ]
    assert verify_export(copied, ENTRY)
    pilot, full = calls.read_text().splitlines()
    assert "--pilot" in pilot and "--sensor-noise envsuite" in pilot
    assert "--last-priority 5" in full and "--pilot" not in full
    # 46 workers at 92 episodes per minute: 30 wall seconds per episode.
    assert "--expected-wall-s 30.0" in full
    run_directory = Path(environment["ROBOT_ROOT"]) / "robot_s3_runs/s3_test"
    assert (run_directory / "pilot/pilot_report.json").is_file()
    assert json.loads((run_directory / "full/pilot_report.json").read_text())["status"] == "pass"


def test_param_sbatch_never_overwrites_an_existing_export(output: Path) -> None:
    environment, _ = _fixture(output)
    existing = Path(environment["POLICIES"]) / "driver_a.param"
    existing.mkdir()
    (existing / "marker").write_text("keep\n", encoding="utf-8")
    subprocess.run(
        ["bash", str(SBATCH)], check=False, env=environment, capture_output=True, text=True
    )
    assert (existing / "marker").read_text() == "keep\n"
    assert not (existing / "final.pt").exists()


def run(output_dir: Path) -> list[tuple[str, str, str]]:
    """Run the batch script checks in the repository suite."""
    output_dir.mkdir(parents=True, exist_ok=True)
    return run_checks(output_dir, globals())

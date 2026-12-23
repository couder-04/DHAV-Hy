"""Exercise preflight and PBS launch contracts with local fixtures."""

import os
import subprocess
import tarfile
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from deep.jobs.s3_tests import __main__ as job
from deep.jobs.s3_tests.policy_source import verify_export
from deep.jobs.s3_tests.runtime import PolicyRuntime, RuntimeSettings
from deep.jobs.s3_tests.simulator_source import scripts_sha256, xml_hashes
from deep.jobs.s3_tests.storage import read_json, write_json

REPO = Path(__file__).resolve().parents[2]


def _executable(path: Path, text: str) -> None:
    path.write_text("#!/bin/bash\nset -euo pipefail\n" + text, encoding="utf-8")
    path.chmod(0o755)


def test_policy_refetch_preserves_legacy_and_preflight_rejects_invalid_source(output: Path) -> None:
    source = output / "pulsar_design"
    tool_path = Path("deep/jobs/s3_tests/policy_source.py")
    (source / tool_path.parent).mkdir(parents=True)
    (source / tool_path).write_bytes((REPO / tool_path).read_bytes())
    entry = {"name": "driver", "repo": "org/policies", "commit": "1" * 40, "path": "export"}
    manifest = source / "deep/s3/policies.json"
    write_json(manifest, {"drivers": [entry]})
    policies = output / "s3_policies"
    legacy = policies / "driver"
    legacy.mkdir(parents=True)
    (legacy / "deploy.yaml").write_text("legacy", encoding="utf-8")
    (legacy / "policy.pt").write_bytes(b"legacy policy")
    export = output / "archive/export"
    export.mkdir(parents=True)
    (export / "deploy.yaml").write_text("{}", encoding="utf-8")
    (export / "policy.pt").write_bytes(b"mock policy")
    archive = output / "export.tgz"
    with tarfile.open(archive, "w:gz") as stream:
        stream.add(export.parent, arcname="pinned")
    _executable(output / "curl", 'cat >/dev/null\ncp "$TEST_ARCHIVE" "${@: -1}"\n')
    command = ["bash", str(REPO / "garuda/fetch_s3_policies_tar.sh")]
    env = os.environ | {
        "PATH": f"{output}:{os.environ['PATH']}",
        "GH_TOKEN": "synthetic-token",
        "PULSAR_ROOT": str(output),
        "S3_SOURCE": source.name,
        "TEST_ARCHIVE": str(archive),
    }
    subprocess.run(command, env=env, check=True, capture_output=True)
    (destination,) = policies.glob("driver.*")
    assert (legacy / "deploy.yaml").read_text() == "legacy"
    assert (legacy / "policy.pt").read_bytes() == b"legacy policy"
    assert sorted(path.name for path in legacy.iterdir()) == ["deploy.yaml", "policy.pt"]
    assert set(verify_export(destination, entry)) == {"deploy.yaml", "policy.pt"}
    subprocess.run(command, env=env, check=True, capture_output=True)
    assert list(policies.glob("driver.*")) == [destination]

    settings = RuntimeSettings(output, policies, manifest, output, "mock", 10)
    source_path = destination / "SOURCE.json"
    record = read_json(source_path)
    with (
        patch(
            "deep.jobs.s3_tests.runtime.import_module",
            return_value=SimpleNamespace(__version__="3.10.0"),
        ),
        patch("deep.jobs.s3_tests.runtime._load_drivers") as loader,
    ):
        for expected_error in ("commit mismatch", "MD5 mismatch"):
            if expected_error.startswith("commit"):
                write_json(source_path, record | {"commit": "2" * 40})
            else:
                write_json(source_path, record)
                (destination / "policy.pt").write_bytes(b"tampered mock")
            try:
                PolicyRuntime(settings, "x")
            except RuntimeError as error:
                assert expected_error in str(error)
            else:
                raise AssertionError(f"preflight accepted {expected_error}")
        loader.assert_not_called()
    rejected = subprocess.run(command, env=env, check=False, capture_output=True)
    assert rejected.returncode != 0 and b"MD5 mismatch" in rejected.stderr
    assert (destination / "policy.pt").read_bytes() == b"tampered mock"


def _check_mujoco_version_preflight(settings: RuntimeSettings) -> None:
    with patch(
        "deep.jobs.s3_tests.runtime.import_module",
        return_value=SimpleNamespace(__version__="3.9.0"),
    ):
        try:
            PolicyRuntime(settings, "x")
        except ValueError as error:
            assert "S3 requires MuJoCo 3.10.0" in str(error)
        else:
            raise AssertionError("preflight accepted the wrong version")


def test_plan_tracks_simulator_assets_and_noise_and_rejects_drift(output: Path) -> None:
    scripts = output / "scripts"
    scripts.mkdir()
    (scripts / "evaluator.py").write_text("# evaluator", encoding="utf-8")
    robot = output / "robot.xml"
    robot.write_text("<mujoco/>", encoding="utf-8")
    scene = '<mujoco><include file="robot.xml"/></mujoco>'
    nodes, code_hash = output / "nodes", output / "CODE_HASH"
    nodes.write_text("node1\n", encoding="utf-8")
    code_hash.write_text("a" * 64, encoding="utf-8")
    args = Namespace(
        out=output,
        nodes_file=nodes,
        node="node1",
        pilot=False,
        code_hash_file=code_hash,
        scripts=scripts,
        policies_dir=output,
        manifest=output / "manifest.json",
        job_tag="fixture",
        expected_wall_s=1,
        sensor_noise="off",
        seed=313,
        started_at_s=10,
        budget_hours=1,
        workers=1,
    )

    def sources() -> dict:
        return {
            "mujoco_version": "3.10.0",
            "evaluator_scripts_sha256": scripts_sha256(scripts),
            "xml": xml_hashes(scene, output),
        }

    def begin() -> str:
        runtime = SimpleNamespace(
            ranges={},
            policies={},
            provenance={"actuator": "fixture", "actuator_version": 1},
            simulator_sources=sources(),
        )
        with (
            patch.object(job, "PolicyRuntime", return_value=runtime),
            patch.object(job, "ProcessPoolExecutor", side_effect=RuntimeError("worker boundary")),
        ):
            try:
                job._run(args, output, output / "STOP")
            except RuntimeError as error:
                assert str(error) == "worker boundary"
        return read_json(output / "plan.json")["cell_plan_sha256"]

    settings = RuntimeSettings(scripts, output, args.manifest, output, "mock", 1)
    _check_mujoco_version_preflight(settings)

    original = begin()
    assert read_json(output / "plan.json")["simulator"] == sources()
    for path in (scripts / "evaluator.py", robot):
        path.write_text(path.read_text() + "\n", encoding="utf-8")
        try:
            begin()
        except ValueError as error:
            assert "different cell plan" in str(error)
        else:
            raise AssertionError(f"resume accepted modified {path.name}")
    (output / "plan.json").unlink()
    changed_assets = begin()
    assert changed_assets != original
    plan_hashes = {changed_assets}
    for mode in ("collection", "envsuite"):
        args.sensor_noise = mode
        try:
            begin()
        except ValueError as error:
            assert "different cell plan" in str(error)
        else:
            raise AssertionError(f"resume accepted sensor noise mode {mode}")
        (output / "plan.json").unlink()
        plan_hash = begin()
        assert plan_hash not in plan_hashes
        plan_hashes.add(plan_hash)
        plan = read_json(output / "plan.json")
        assert plan["sensor_noise"] == mode
        assert plan["world"]["sensor_noise"] is (mode == "collection")


def test_xml_hashes_accept_mujoco_comments_strict_xml_rejects(output: Path) -> None:
    """The organisers' robot XML has "--" inside a comment; MuJoCo loads it, so must we."""
    robot = output / "robot.xml"
    robot.write_text(
        '<mujoco model="robot">\n  <!-- see the LICENSE in this\n'
        "       asset directory -- this file is not Apache -->\n"
        '  <include file="parts.xml"/>\n</mujoco>\n',
        encoding="utf-8",
    )
    (output / "parts.xml").write_text("<mujocoinclude/>\n", encoding="utf-8")
    scene = (
        '<mujoco>\n  <include file="robot.xml"/>\n  <!-- <include file="gone.xml"/> -->\n</mujoco>'
    )
    hashes = xml_hashes(scene, output)
    assert set(hashes) == {"generated_scene_sha256", "xml:robot.xml", "xml:parts.xml"}


def test_pbs_pilot_uses_submit_resources_and_allocated_workers(output: Path) -> None:
    pbs = REPO / "garuda/s3_tests.pbs"
    (pilot_command,) = [line for line in pbs.read_text().splitlines() if "qsub" in line]
    assert "select=1:ncpus=$NCPUS:mem=$MEM:host=nodeN" in pilot_command
    source = output / "pulsar_design"
    for name in ("deep", "garuda"):
        (source / name).mkdir(parents=True)
    (source / "garuda/s3_tests.pbs").write_bytes(pbs.read_bytes())
    nodes = output / "nodefile"
    nodes.write_text("node7\n", encoding="utf-8")
    # garuda's PBS prints only the text form; long values wrap onto tab-led lines.
    _executable(
        output / "qstat",
        """printf 'Job Id: 101.cluster\\n    exec_host = node7/0*16\\n'\n"""
        """printf '    exec_vnode = (node7:n\\n'\n"""
        """printf '\\tcpus=16:mem=41943040kb)\\n    Hold_Types = n\\n'\n""",
    )
    _executable(
        output / "pbsdsh",
        # Like garuda's pbsdsh: the program must follow "--", options before it.
        '[ "$3" = "--" ] || exit 9\n'
        'job_dir="$9/s3_runs/${12}/jobs/${11}"\nprintf "%s\\n" "$8" > "$job_dir/workers"\n'
        'touch "$job_dir/$7.success"\n',
    )
    env = os.environ | {
        "PATH": f"{output}:{os.environ['PATH']}",
        "PBS_JOBID": "101.cluster",
        "PBS_NODEFILE": str(nodes),
        "PULSAR_ROOT": str(output),
        "PILOT": "1",
        "S3_SOURCE": source.name,
        "RUN_NAME": "pilot",
        "SENSOR_NOISE": "envsuite",
        "S3_SENSOR_NOISE": "collection",
    }
    result = subprocess.run(["bash", str(pbs)], env=env, check=False, capture_output=True)
    directory = output / "s3_runs/pilot/jobs/101"
    assert result.returncode == 0, (directory / "node7.log").read_text()
    assert (directory / "workers").read_text() == "14\n"
    assert "--sensor-noise\nenvsuite\n--pilot\n" in (directory / "args").read_text()

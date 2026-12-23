"""Kaggle relay and vast.ai plan: dry-run commands, manifest round trip, privacy refusals."""

import contextlib
import io
import json
import os
import subprocess
from pathlib import Path
from unittest.mock import patch

from deep.jobs.kaggle.manifest import (
    MANIFEST_FILE,
    ManifestMismatchError,
    verify_manifest,
    write_manifest,
)
from deep.jobs.kaggle.relay import (
    DatasetNotPrivateError,
    DatasetRef,
    KaggleRelay,
    checked,
    create_command,
    download_command,
    version_command,
)
from deep.jobs.vast.plan import (
    DEPLOY_KEY_ENV,
    KAGGLE_CREDENTIALS_ENV,
    SETUP_SCRIPT,
    SecretLeakError,
    VastJob,
    plan_steps,
    run_plan,
    stage,
)
from tests.s3 import run_checks

DATASET = DatasetRef.parse("someone/pulsar-relay")
FAKE_TOKEN = "fake-token-0123456789abcdef"
BANNED_WORD = "x" + "terra"  # built from parts so this file does not contain it
FILES_DIR = (Path(__file__).resolve().parents[2] / "deep" / "jobs").as_posix()


def _folder(output: Path) -> Path:
    folder = output / "relay"
    (folder / "sub").mkdir(parents=True)
    (folder / "a.npy").write_bytes(b"\x00\x01" * 100)
    (folder / "sub" / "b.json").write_text('{"x": 1}')
    return folder


def test_dry_run_command_lines(output: Path) -> None:
    folder = _folder(output)
    assert create_command(folder) == [
        "kaggle", "datasets", "create", "-p", str(folder), "-r", "zip", "-q",
    ]  # fmt: skip
    assert version_command(folder, "v2")[3:7] == ["-p", str(folder), "-m", "v2"]
    assert download_command(DATASET, output / "d")[3] == "someone/pulsar-relay"
    for command in (["kaggle", "datasets", "create", "--public"], ["x", "-u"], ["x", "--update"]):
        try:
            checked(command)
        except ValueError:
            continue
        raise AssertionError(f"{command} must be refused")
    printed = []
    relay = KaggleRelay(printed.append, output / "scratch", is_executed=False)
    with contextlib.redirect_stdout(io.StringIO()):
        relay.push(folder, DATASET, version_message=None)
        relay.pull(DATASET, output / "download")
    assert [command[2] for command in printed] == ["create", "metadata", "metadata", "download"]
    metadata = json.loads((folder / "dataset-metadata.json").read_text())
    assert metadata["isPrivate"] is True and metadata["id"] == "someone/pulsar-relay"
    assert not any("--public" in command for command in printed)


def test_manifest_round_trip(output: Path) -> None:
    folder = _folder(output)
    hashes = write_manifest(folder)
    assert sorted(hashes) == ["a.npy", "sub/b.json"]
    assert verify_manifest(folder) == hashes
    (folder / "sub" / "b.json").write_text('{"x": 2}')
    try:
        verify_manifest(folder)
    except ManifestMismatchError as error:
        assert "changed ['sub/b.json']" in str(error)
    else:
        raise AssertionError("a changed file must fail the manifest")
    (folder / "sub" / "b.json").write_text('{"x": 1}')
    (folder / "extra.txt").write_text("x")
    try:
        verify_manifest(folder)
    except ManifestMismatchError as error:
        assert "extra ['extra.txt']" in str(error)
    else:
        raise AssertionError("an extra file must fail the manifest")
    assert MANIFEST_FILE not in hashes


def _mocked_kaggle(visibility: object, calls: list) -> callable:
    """Pretend to be the kaggle CLI: metadata writes a read-back file with ``visibility``."""

    def runner(command: list[str]) -> None:
        calls.append(command[2])
        if command[2] == "metadata":
            destination = Path(command[command.index("-p") + 1])
            destination.mkdir(parents=True, exist_ok=True)
            info = {} if visibility is None else {"isPrivate": visibility}
            (destination / "dataset-metadata.json").write_text(json.dumps({"info": info}))

    return runner


def test_refuses_non_private_dataset(output: Path) -> None:
    for visibility in (False, None, "true"):
        calls: list[str] = []
        relay = KaggleRelay(
            _mocked_kaggle(visibility, calls), output / str(visibility), is_executed=True
        )
        try:
            relay.pull(DATASET, output / "never")
        except DatasetNotPrivateError:
            pass
        else:
            raise AssertionError(f"visibility {visibility!r} must stop the pull")
        assert calls == ["metadata"]  # nothing downloaded
        calls.clear()
        try:
            relay.push(_folder(output / f"v{visibility}"), DATASET, version_message="v2")
        except DatasetNotPrivateError:
            pass
        else:
            raise AssertionError("a version must never be added to a non-private dataset")
        assert calls == ["metadata"]  # checked before the upload
    calls = []
    relay = KaggleRelay(_mocked_kaggle(True, calls), output / "ok", is_executed=True)
    relay.push(_folder(output / "private"), DATASET, version_message="v3")
    assert calls == ["metadata", "version", "metadata"]


def _job() -> VastJob:
    return VastJob(
        offer_query="gpu_name=RTX_4090 num_gpus=1",
        image="pytorch/pytorch:latest",
        disk_gb=80,
        label="s4_b0_seed0",
        repo_ssh_url="git@github.com:example/deep.git",
        repo_commit="0" * 40,
        data_dataset="someone/pulsar-data",
        relay_dataset="someone/pulsar-relay",
        run_command="python -m deep.s4.train --config b0.json",
        analysis_command="python -m deep.standard_report run",
        checkpoint_source_dir="/workspace/deep/runs/b0/checkpoints",
    )


def test_vast_plan_never_prints_secrets(output: Path) -> None:
    key_path = output / "secret_dir" / "id_ed25519_readonly"
    environment = {
        DEPLOY_KEY_ENV: str(key_path),
        KAGGLE_CREDENTIALS_ENV: str(output / "secret_dir" / "kaggle.json"),
        "KAGGLE_KEY": FAKE_TOKEN,
    }
    with patch.dict(os.environ, environment):
        staging = output / "staging"
        stage(_job(), staging)
        steps = plan_steps(_job(), staging, (123, 456), "40022 ssh5.vast.ai")
        printed, executed = io.StringIO(), []
        with contextlib.redirect_stdout(printed):
            run_plan(steps, is_executed=False)
            run_plan(steps, is_executed=True, runner=executed.append)
        text = printed.getvalue() + (staging / "job.env").read_text()
        assert FAKE_TOKEN not in text and str(key_path) not in text and "secret_dir" not in text
        assert f"local:${DEPLOY_KEY_ENV}" in text and "DRY RUN: vastai create instance 123" in text
        assert any(f"local:{key_path}" in command for command in executed)  # resolved only to run
        assert [command[0] for command in executed][:3] == ["vastai", "vastai", "vastai"]
        leaky = VastJob(**{**_job().__dict__, "run_command": f"train --token {FAKE_TOKEN}"})
        try:
            stage(leaky, output / "staging_leaky")
        except SecretLeakError:
            pass
        else:
            raise AssertionError("a token in the job must be refused")
    assert BANNED_WORD not in SETUP_SCRIPT.read_text().lower()
    for path in Path(FILES_DIR).glob("[kv]a*/*"):
        if path.is_file() and path.suffix in {".py", ".sh"}:
            assert BANNED_WORD not in path.read_text().lower(), path


def test_setup_script_dry_run(output: Path) -> None:
    staging = output / "staging"
    stage(_job(), staging)
    result = subprocess.run(
        ["bash", str(staging / "setup_instance.sh")],
        env={"PATH": os.environ["PATH"], "HOME": str(output), "DRY_RUN": "1"},
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    lines = result.stdout
    assert "+ git clone git@github.com:example/deep.git /workspace/deep" in lines
    assert "uv sync --project /workspace/deep/envs/s4" in lines
    assert "deep.jobs.kaggle pull someone/pulsar-data /workspace/data --execute" in lines
    assert "every 900 s" in lines and "checkpoint" in lines
    assert "deploy_key" not in lines and "kaggle.json" not in lines


def run(output_dir: Path) -> list[tuple[str, str, str]]:
    """Run the relay and vast checks."""
    return run_checks(output_dir, globals())

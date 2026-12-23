"""Check Kaggle metadata freshness and both nested relay archive layouts."""

from pathlib import Path
from shutil import copytree
from zipfile import ZipFile

from deep.jobs.kaggle.archive import PAYLOAD_FILE
from deep.jobs.kaggle.manifest import MANIFEST_FILE, verify_manifest, write_manifest
from deep.jobs.kaggle.relay import KaggleRelay
from tests.infra.test_relay_and_vast import DATASET, _folder
from tests.s3 import run_checks


def test_each_visibility_read_requires_new_metadata(output: Path) -> None:
    destinations = []

    def metadata(command: list[str]) -> None:
        destination = Path(command[command.index("-p") + 1])
        assert destination.is_dir()
        destinations.append(destination)
        if len(destinations) == 1:
            (destination / "dataset-metadata.json").write_text('{"isPrivate": true}')

    relay = KaggleRelay(metadata, output, is_executed=True)
    relay.check_visibility(DATASET)
    try:
        relay.check_visibility(DATASET)
    except FileNotFoundError:
        assert destinations[0] != destinations[1]
    else:
        raise AssertionError("a missing read-back must stop the relay")


def test_nested_relay_round_trip(output: Path) -> None:
    source = _folder(output)
    transport = output / "transport"

    def runner(command: list[str]) -> None:
        destination = Path(command[command.index("-p") + 1])
        match command[2]:
            case "create":
                assert {path.name for path in destination.iterdir()} == {
                    PAYLOAD_FILE,
                    MANIFEST_FILE,
                    "dataset-metadata.json",
                }
                copytree(destination, transport)
            case "metadata":
                (destination / "dataset-metadata.json").write_text('{"isPrivate": true}')
            case "download":
                copytree(transport, destination)

    relay = KaggleRelay(runner, output / "scratch", is_executed=True)
    relay.push(source, DATASET, version_message=None)
    destination = output / "download"
    relay.pull(DATASET, destination)
    assert verify_manifest(destination) == verify_manifest(source)


def test_relay_pulls_legacy_kaggle_directory_zip(output: Path) -> None:
    source = output / "original"
    (source / "checkpoints").mkdir(parents=True)
    (source / "checkpoints/model.bin").write_bytes(b"fake checkpoint")
    hashes = write_manifest(source)
    download = output / "download"

    def runner(command: list[str]) -> None:
        folder = Path(command[command.index("-p") + 1])
        if command[2] == "metadata":
            (folder / "dataset-metadata.json").write_text('{"isPrivate": true}')
        else:
            folder.mkdir()
            (folder / MANIFEST_FILE).write_bytes((source / MANIFEST_FILE).read_bytes())
            with ZipFile(folder / "checkpoints.zip", "w") as archive:
                archive.write(source / "checkpoints/model.bin", "model.bin")

    relay = KaggleRelay(runner, output / "scratch", is_executed=True)
    relay.pull(DATASET, download)
    assert verify_manifest(download) == hashes


def run(output_dir: Path) -> list[tuple[str, str, str]]:
    """Run the relay and vast checks."""
    return run_checks(output_dir, globals())

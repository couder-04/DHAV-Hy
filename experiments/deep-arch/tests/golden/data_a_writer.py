"""Exercise the collector's saved files with stub drivers and no worker pool."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from deep.data.collection import CollectionConfig, EpisodeRunner, cli
from deep.data.collection.episode_parts import RecordedTick
from deep.s0.sampler import World
from deep.s2 import plots


def _stub_runtime():
    return SimpleNamespace(
        policy=None,
        kp=np.arange(16),
        kd=np.arange(16) * 2.0,
        per_joint_scale=np.arange(16) / 4.0,
        actuator=SimpleNamespace(),
    )


def _record_fake_episode(runner, episode_index, _world_parameters, _scene_tag):
    frame = np.arange(3, dtype=np.float64)
    runner.recording.append(
        RecordedTick(
            seen_frame=frame,
            clean_frame=frame + 1,
            sent_action=(frame + 2).astype(np.float32),
            truth=(frame + 3).astype(np.float32),
            elapsed_s=episode_index,
            episode_index=episode_index,
        )
    )
    return {"episode": episode_index, "ticks": 1}


def part_signatures(output_dir, hash_json, array_signature):
    driver_dir = output_dir / "fake_driver"
    driver_dir.mkdir(exist_ok=True)
    (driver_dir / "final.pt").touch()
    (driver_dir / "deploy.yaml").write_text(
        '{"twist_command": {"lin_vel_x": [-0.5, 2.1], "ang_vel_z": [-1.5, 1.5]}}',
        encoding="utf-8",
    )
    parts_dir = output_dir / "parts"
    parts_dir.mkdir(exist_ok=True)
    modules = {
        "torch": SimpleNamespace(set_num_threads=lambda _: None),
        "yaml": SimpleNamespace(safe_load=json.load),
        "eval_policy_dhav1w": SimpleNamespace(
            build_runtime=lambda *args, **kwargs: _stub_runtime()
        ),
        "sim2sim_mujoco_dhav1w": SimpleNamespace(),
        "_scene_builder": SimpleNamespace(),
    }
    settings = {
        "scripts": str(driver_dir),
        "drivers": [str(driver_dir)],
        "out": str(parts_dir),
        "duration": 3.0,
        "cmd_mode": "independent",
        "hold": "exponential",
        "episode_timeout": 0,
    }
    with (
        patch.dict(sys.modules, modules),
        patch.object(sys, "path", sys.path.copy()),
        patch.object(EpisodeRunner, "run", _record_fake_episode),
        patch.object(cli.signal, "signal"),
    ):
        cli.worker(cli.WorkerJob(2, [(21, {}), (22, {})], CollectionConfig.from_dict(settings)))
    filenames = sorted(path.name for path in parts_dir.iterdir())
    metadata = json.loads((parts_dir / filenames[0]).read_text(encoding="utf-8"))
    with np.load(parts_dir / filenames[1]) as archive:
        return {
            "filenames": hash_json(filenames),
            "metadata_keys": hash_json(list(metadata)),
            "metadata": hash_json(metadata),
            "array_keys": hash_json(archive.files),
            "arrays": {name: array_signature(archive[name]) for name in archive.files},
        }


def manifest_signatures(output_dir, hash_json, array_signature):
    manifests_dir = output_dir / "manifests"
    world = World.from_parameters({"seed": 271.0, "driver": 0.0})
    fake_sampler = SimpleNamespace(draw_many=lambda *args, **kwargs: ([world], {"count": 1}))
    arguments = [
        "collect.py",
        "--scripts",
        "organisers",
        "--drivers",
        "first,second",
        "--out",
        str(manifests_dir),
        "--episodes",
        "1",
        "--raw",
    ]
    with (
        patch.object(sys, "argv", arguments),
        patch.object(cli, "WorldSampler", return_value=fake_sampler),
        patch.object(
            cli,
            "worlds_to_matrix",
            return_value=(np.array([[271.0, 0.0]], dtype=np.float32), ["seed", "driver"]),
        ),
        patch.object(cli, "ProcessPoolExecutor"),
        patch.object(cli, "as_completed", return_value=()),
        patch.object(plots, "plot_worlds"),
    ):
        cli.main()
    filenames = sorted(path.name for path in manifests_dir.iterdir())
    manifest = json.loads((manifests_dir / "collect.json").read_text(encoding="utf-8"))
    manifest["args"]["out"] = "<OUTPUT>"
    with np.load(manifests_dir / "worlds.npz") as archive:
        return {
            "filenames": hash_json(filenames),
            "manifest_keys": hash_json(list(manifest)),
            "argument_keys": hash_json(list(manifest["args"])),
            "manifest": hash_json(manifest),
            "array_keys": hash_json(archive.files),
            "arrays": {name: array_signature(archive[name]) for name in archive.files},
        }

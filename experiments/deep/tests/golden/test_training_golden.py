"""Compare packed and legacy training against pre-refactor CPU captures."""

import hashlib
import json
import tempfile
import traceback
from pathlib import Path

import numpy as np
import torch

from deep.training import checkpoint_io, run_config, sampler, schedule, sources, trainer
from tests.data import test_s2data
from tests.training import test_train_p1, test_trainer

GOLDEN_PATH = Path(__file__).with_name("training.json")
CHECKPOINT_DIR = Path(__file__).with_name("training_ckpt")
ARM_NAMES = ("mlp5", "tcn", "h1")
UPDATE_COUNT = 6
METRIC_VOLATILE_FIELDS = ("elapsed_s", "updates_per_s", "gpu_mem_mb")


def _json_hash(value):
    encoded = json.dumps(value, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _array_hash(array):
    return [str(array.dtype), list(array.shape), hashlib.sha256(array.tobytes()).hexdigest()]


def _state_hash(state_dict):
    return {
        "keys": _json_hash(list(state_dict)),
        "tensors": {
            name: _array_hash(tensor.detach().cpu().numpy()) for name, tensor in state_dict.items()
        },
    }


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _prediction_hash(path):
    with np.load(path) as arrays:
        return {
            "keys": _json_hash(arrays.files),
            "arrays": {name: _array_hash(arrays[name]) for name in arrays.files},
        }


def _schedule_hashes(source):
    settings = run_config.train_cfg(test_trainer.cfg_of(updates=UPDATE_COUNT))
    episode_keys = [source.view.keys[index] for index in source.sets["train"]]
    episode_sampler = sampler.EpisodeSampler(
        len(episode_keys), settings["seed"], settings["batch_episodes"]
    )
    batches = np.stack([episode_sampler.batch_at(update_index) for update_index in range(3)])
    update_count = schedule.n_updates(settings, len(episode_keys))
    rates = np.array(
        [schedule.lr_at(update_index, update_count, settings["lr"]) for update_index in range(7)]
    )
    return {
        "indices": _array_hash(batches),
        "episode_keys": _json_hash([[episode_keys[index] for index in batch] for batch in batches]),
        "learning_rates": _array_hash(rates),
        "update_count": _json_hash(update_count),
    }


def _packed_hashes(out_dir, source, arm_name):
    config = test_trainer.cfg_of(arm_name, updates=UPDATE_COUNT)
    trainer.run(source, config, out_dir)
    done = _read_json(out_dir / "DONE.json")
    assert trainer.done_ok(out_dir) == done
    for name in ("elapsed_s", "resume_key"):
        del done[name]
    # The metrics file includes timings and final.pt includes the resume key.
    for name in ("metrics.jsonl", "checkpoint/final.pt"):
        done["files"][name] = None
    metrics = [
        json.loads(line)
        for line in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    metric_keys = [sorted(record) for record in metrics]
    for record in metrics:
        for name in METRIC_VOLATILE_FIELDS:
            del record[name]
    final_checkpoint = torch.load(
        out_dir / "checkpoint" / "final.pt", map_location="cpu", weights_only=False
    )
    model_state = final_checkpoint.pop("state_dict")
    final_checkpoint.pop("resume_key")
    return {
        "metrics_keys": _json_hash(metric_keys),
        "metrics": _json_hash(metrics),
        "state_dict": _state_hash(model_state),
        "final_checkpoint": _json_hash(final_checkpoint),
        "val_score": _prediction_hash(out_dir / "val_score_pred.npz"),
        "calibration": _json_hash(_read_json(out_dir / "calibration.json")),
        "done": _json_hash(done),
    }


def _resume(out_dir, source):
    config = test_trainer.cfg_of(updates=UPDATE_COUNT, ckpt_every=2)
    kill_config = {**config, "train": {**config["train"], "_kill_at": 5}}
    try:
        trainer.run(source, kill_config, out_dir)
    except checkpoint_io.Killed:
        pass
    else:
        raise AssertionError("kill hook did not stop training")
    checkpoint_dir = out_dir / "checkpoint"
    sidecar = _read_json(checkpoint_dir / "slot1.json")
    before_resume = _load_generation(checkpoint_dir, sidecar["resume_key"])
    done = trainer.run(source, config, out_dir)
    assert done["resumed"] == [4]
    return {
        "generation": before_resume,
        "resumed": _json_hash(done["resumed"]),
        "state_dict": _state_hash(test_trainer.state(out_dir)),
    }


def _load_generation(checkpoint_dir, old_key):
    state, slot, rejected = checkpoint_io.load_checkpoint(checkpoint_dir, old_key)
    assert slot == "slot1" and not rejected and state["update"] == 4
    assert state["resume_key"] == old_key
    return {
        "keys": _json_hash(sorted(state)),
        "model": _state_hash(state["model"]),
        "sampler": _json_hash(state["sampler"]),
    }


def _legacy_hashes(out_dir, collect_dir, config):
    test_train_p1.train_run(out_dir, collect_dir, config)
    report = _read_json(out_dir / "report.json")
    for name in ("git_commit", "train_s"):
        del report["run"][name]
    return {
        "prediction": _prediction_hash(out_dir / "val_pred.npz"),
        "report": _json_hash(report),
    }


def _cases(out_dir):
    fixture = test_s2data.build(out_dir / "pack_fixture")
    source = sources.PackedSource(fixture["pack"], fixture["split"])
    yield "sampler_and_schedule", _schedule_hashes, (source,)
    for arm_name in ARM_NAMES:
        yield arm_name, _packed_hashes, (out_dir / arm_name, source, arm_name)
    yield "resume", _resume, (out_dir / "resume", source)
    collect_dir = test_train_p1.write_collect(out_dir / "legacy_fixture")
    for name, config in (("legacy_h1", test_train_p1.H1), ("legacy_ridge", test_train_p1.RIDGE)):
        yield name, _legacy_hashes, (out_dir / name, collect_dir, config)
    sidecar = _read_json(CHECKPOINT_DIR / "slot1.json")
    yield "old_checkpoint", _load_generation, (CHECKPOINT_DIR, sidecar["resume_key"])


def run(out_dir):
    expected = _read_json(GOLDEN_PATH)
    results = []
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_dir) as capture_dir:
        for name, capture, arguments in _cases(Path(capture_dir)):
            try:
                actual = capture(*arguments)
                golden = expected[name]
                differences = [field for field in actual if actual[field] != golden.get(field)]
                assert actual == golden, f"golden fields differ: {differences}"
                if name == "resume":
                    assert actual["state_dict"] == expected["mlp5"]["state_dict"]
            except Exception:
                results.append((name, "FAIL", traceback.format_exc()))
            else:
                results.append((name, "pass", ""))
    return results

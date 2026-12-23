"""SHA-256 helpers, the code snapshot hashed into every run, and the resume key."""

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from deep.training.run_config import NOT_IN_KEY, config_for_hash

if TYPE_CHECKING:
    from deep.training.preparation import Prepared

HERE = Path(__file__).resolve().parent
READ_BLOCK_BYTES = 1 << 22

# The code that shapes a run: its file names and bytes go into every resume key.
CODE = [
    "training/trainer.py",
    "training/run_config.py",
    "training/hashing.py",
    "training/sources.py",
    "training/preparation.py",
    "training/store.py",
    "training/raw_sets.py",
    "training/label_controls.py",
    "training/driver_targets.py",
    "training/tick_periods.py",
    "training/trainer_logging.py",
    "training/round3_summary.py",
    "training/accumulation.py",
    "training/clipped_loss.py",
    "training/run_outputs.py",
    "training/sampler.py",
    "training/schedule.py",
    "training/stitched_sampler.py",
    "training/stitched_sequence.py",
    "training/stitched_training.py",
    "training/stitched_prediction.py",
    "training/checkpoint_io.py",
    "training/prediction.py",
    "training/prediction_files.py",
    "s2/losses.py",
    "s2/sigma_floors.py",
    "s2/spike_losses.py",
    "s2/networks/__init__.py",
    "s2/networks/age.py",
    "s2/networks/attention.py",
    "s2/networks/base.py",
    "s2/networks/blocks.py",
    "s2/networks/chunk.py",
    "s2/networks/driver_judge.py",
    "s2/networks/evidence.py",
    "s2/networks/config.py",
    "s2/networks/fades.py",
    "s2/networks/gru.py",
    "s2/networks/h1.py",
    "s2/networks/h1_attention.py",
    "s2/networks/h1_legacy.py",
    "s2/networks/h1_parts.py",
    "s2/networks/head_projection.py",
    "s2/networks/spike_heads.py",
    "s2/networks/h1_sequence.py",
    "s2/networks/lru.py",
    "s2/networks/mlp.py",
    "s2/networks/registry.py",
    "s2/networks/store_updates.py",
    "s2/networks/tcn.py",
    "s2/networks/tokens.py",
    "s2/features/__init__.py",
    "s2/features/array_backend.py",
    "s2/features/backends.py",
    "s2/features/batch.py",
    "s2/features/calibration.py",
    "s2/features/config.py",
    "s2/features/delay_lags.py",
    "s2/features/events.py",
    "s2/features/evidence_stores.py",
    "s2/features/kinematics.py",
    "s2/features/physics.py",
    "s2/features/running_means.py",
    "s2/features/streaming.py",
    "s2/features/thin_filter.py",
    "s2/baselines.py",
    "data/episodes.py",
    "data/labels.py",
    "data/bundles.py",
    "data/sequence_bundles.py",
    "s2/targets/__init__.py",
    "s2/targets/groups.py",
    "s2/targets/heads.py",
    "s1/__init__.py",
    "s1/frame_layout.py",
    "s1/physics_channels.py",
    "s1/fills.py",
    "s1/history.py",
    "s0/__init__.py",
    "s0/parameters.py",
    "s0/physics.py",
    "s0/sampler.py",
    "s0/commands.py",
    "data/split/__init__.py",
    "data/split/builder.py",
    "data/split/groups.py",
    "data/split/heldout.py",
    "data/split/keys.py",
    "data/pack/__init__.py",
    "data/pack/format.py",
    "data/pack/shard.py",
    "data/pack/verify.py",
    "data/pack/view.py",
    "data/pack/writer.py",
    "data/cleaning/__init__.py",
    "data/cleaning/checks.py",
    "data/cleaning/filters.py",
    "data/cleaning/masks.py",
    "data/cleaning/measurements.py",
    "data/cleaning/raw.py",
    "data/cleaning/report.py",
    "data/cleaning/rules.py",
    "data/analysis/__init__.py",
    "data/analysis/coverage.py",
    "data/analysis/information.py",
    "data/analysis/statistics.py",
    "data/analysis/summary.py",
    "data/collection/sensor_wrapper.py",
]


def sha_bytes(data: bytes) -> str:
    """Return the SHA-256 hex digest of bytes."""
    return hashlib.sha256(data).hexdigest()


def sha_file(path: str | Path, chunk: int = READ_BLOCK_BYTES) -> str:
    """Return the SHA-256 hex digest of one file, read in blocks of chunk bytes."""
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def canon(value: Any) -> str:  # noqa: ANN401 - any JSON value
    """Return the canonical JSON text of a value (sorted keys, no spaces)."""
    return json.dumps(value, sort_keys=True, default=str, separators=(",", ":"))


def code_hash(files: list[str] = CODE) -> str:
    """Return the SHA-256 over the code that shapes a run (file names and bytes)."""
    digest = hashlib.sha256()
    for relative_path in files:
        path = HERE.parent / relative_path
        digest.update(relative_path.encode())
        digest.update(path.read_bytes() if path.exists() else b"<missing>")
    return digest.hexdigest()


def resume_key(cfg: dict[str, Any], prep: "Prepared", train_settings: dict[str, Any]) -> str:
    """Return the SHA-256 of (config, code snapshot, data manifest, split, seed, precision).

    Test hooks and the checkpoint timing are left out: they change no weight.
    """
    config = config_for_hash(cfg)
    config["train"] = {
        name: value for name, value in train_settings.items() if name not in NOT_IN_KEY
    }
    record = dict(
        config=config,
        code=code_hash(),
        data=prep.src.data_id,
        split=prep.src.split_id,
        prep=prep.key,
        seed=train_settings["seed"],
        precision=train_settings["precision"],
    )
    return sha_bytes(canon(record).encode())

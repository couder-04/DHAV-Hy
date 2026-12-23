"""Training data sources: a verified pack with its split, or train.py's collect folders.

A source gives the trainer episodes as dicts: frames (ticks, channels), truth, t (s), tick, events,
world, phys (driver calibration), key, epi, cut (first unsupervised tick, -1 for none) and ok
(ticks,) bool, the supervised rows. The attribute names are read by the trainer and the tests.
"""

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from deep.data import episodes, labels, split
from deep.s1.physics_channels import PhysicsCalibration, frame_channels
from deep.s2 import features, targets
from deep.training.hashing import canon, sha_bytes
from deep.training.prediction import PRED_SETS

LOG = logging.getLogger("s2.trainer")
TRAIN_FRACTION_SEED = 1000  # the fixed shuffle of train keys a fraction takes a prefix of
EPISODE_ARRAYS = ("seen", "truth", "act", "t", "tick", "events")


def select_set(spec: str | list[str] | None, guesses: list[str]) -> list[str]:
    """Return the heads averaged in the per-guess selection score.

    The default uses heads read by a later stage. Motor is deferred until N4 measures the
    driver-cap leak (test plan 20.1 #9).
    """
    if spec in (None, "default"):
        return [
            name
            for name in guesses
            if name in targets.HEAD_BY_NAME_WITH_OPTIONAL
            and targets.HEAD_BY_NAME_WITH_OPTIONAL[name].read_by
            and name != "motor"
        ]
    missing = [guess for guess in spec if guess not in guesses]
    if missing:
        LOG.warning("select_heads not among this run's guesses, left out: %s", missing)
    return [guess for guess in guesses if guess in spec]


class PackedSource:
    """Read the training and validation sets of a data pack.

    Supervise finite frames before the episode cut. Count blow-up episodes in training accounting
    and omit them from the training set. A training fraction below one selects a prefix of a fixed
    shuffle of training keys.
    """

    def __init__(
        self,
        pack_dir: str | Path,
        split_json: str | Path | None = None,
        verify_hashes: bool = True,
        train_frac: float = 1.0,
        filters: dict | None = None,
    ) -> None:
        from deep.data import cleaning, pack  # noqa: PLC0415 - the pack code loads with a pack

        self.view = pack.open_packed(pack_dir, split.SETS, verify_hashes=verify_hashes)
        manifest = self.view.manifest
        if split_json is not None:
            split_record = split.load_split(split_json)
            if manifest.get("split_hash") not in (None, split_record["split_hash"]):
                raise ValueError(
                    f"pack {pack_dir} was built from split {manifest.get('split_hash')}, not "
                    f"{split_record['split_hash']} ({split_json})"
                )
        self.split_id = manifest.get("split_hash")
        self.label_fix_id = manifest.get("label_fix", {}).get("sha256")
        file_hashes = {name: entry["sha256"] for name, entry in manifest["files"].items()}
        self.data_id = sha_bytes(canon(file_hashes).encode())
        row_filters = filters if filters is not None else cleaning.filters(self.view)
        self.row_ok = np.asarray(row_filters["row_ok"])
        self.train_rows = np.asarray(row_filters["train_rows"])
        self.blow = np.asarray(row_filters["episode_blowup"])
        self.cut = np.asarray(row_filters["episode_cut"])
        self.sets = {set_name: self._set_episodes(set_name) for set_name in split.SETS}
        self.dropped_blowup = int(
            sum(
                self.blow[episode]
                for episode in self.view.episode_indices
                if self.view.set_of(episode) == "train"
            )
        )
        if train_frac < 1.0:
            self.sets["train"] = self._train_prefix(train_frac)
        self.fit_set = "val_fit"
        self.score_sets = PRED_SETS
        self.stride = 1

    def _set_episodes(self, set_name: str) -> list[int]:
        """Return the episodes of one set sorted by key (train without the blow-up episodes)."""
        set_code = split.SETS.index(set_name)
        episode_indices = [
            int(episode)
            for episode in self.view.episode_indices
            if int(self.view.arrays["epi_set"][episode]) == set_code
        ]
        if set_name == "train":
            episode_indices = [episode for episode in episode_indices if not self.blow[episode]]
        return sorted(episode_indices, key=lambda episode: self.view.keys[episode])

    def _train_prefix(self, train_frac: float) -> list[int]:
        """Return the train episodes in a prefix of the fixed shuffle (at least 1), key order."""
        shuffled = list(self.sets["train"])
        np.random.default_rng(TRAIN_FRACTION_SEED).shuffle(shuffled)
        keep = set(shuffled[: max(1, int(train_frac * len(shuffled)))])
        return [episode for episode in self.sets["train"] if episode in keep]

    def episode(self, set_name: str, episode_index: int) -> dict[str, Any]:
        """Return one episode of a set (train rows use the train filter, others row_ok)."""
        record = self.view.episode(episode_index, names=EPISODE_ARRAYS)
        first_row, end_row = record["rows"]
        rows = self.train_rows if set_name == "train" else self.row_ok
        return dict(
            frames=np.asarray(record["seen"]),
            truth=np.asarray(record["truth"]),
            t=np.asarray(record["t"], np.float64),
            tick=np.asarray(record["tick"], np.int64),
            events=np.asarray(record["events"], np.float32),
            world=record["world"],
            phys=self.view.manifest["phys"].get(record["driver"], {}),
            key=record["key"],
            epi=episode_index,
            epi_driver=int(self.view.arrays["epi_driver"][episode_index]),
            period_s=record["period"],
            cut=int(self.cut[episode_index]),
            ok=rows[first_row:end_row].copy(),
        )


class LegacySource:
    """Read Phase 1 collect folders using the training and validation split.

    The final run includes the test set. Training follows the Phase 1 sequence cutoff. Validation
    and test score every stride ticks so comparison can join their results with the feature model's
    results.
    """

    def __init__(self, data: object, sp: dict, fc: object, final: bool = False) -> None:
        self.data, self.fc = data, fc
        set_names = ("train", "val") + (("test",) if final else ())
        self.sets = {name: sorted(int(index) for index in sp[name]) for name in set_names}
        self.slices = {
            int(data.epi[first]): (first, end) for first, end in episodes.episode_slices(data.epi)
        }
        self.data_id = data.digest
        sets_without_test = {name: ids for name, ids in self.sets.items() if name != "test"}
        self.split_id = sha_bytes(canon(sets_without_test).encode())
        self.label_fix_id: str | None = None
        self.fit_set = "val"
        self.score_sets = ("val",) + (("test",) if final else ())
        self.stride = fc.stride
        self.dropped_blowup = 0

    def episode(self, set_name: str, episode_index: int) -> dict[str, Any]:
        """Return one episode; with drop_after_fall the rows from the first bad tick on are off."""
        data, (first, end) = self.data, self.slices[episode_index]
        truth, time_s = data.truth[first:end], data.t[first:end]
        ok = np.ones(end - first, bool)
        fall_tick, _ = episodes.first_bad(truth)
        is_cut = self.fc.drop_after_fall and fall_tick is not None
        if is_cut:
            ok[fall_tick:] = False
        return dict(
            frames=(data.seen if self.fc.seen == "seen" else data.clean)[first:end],
            truth=truth,
            t=np.asarray(time_s, np.float64),
            tick=np.arange(end - first, dtype=np.int64),
            events=labels.event_tags(truth, time_s)[0].astype(np.float32),
            world=episodes.world_of(data, episode_index),
            phys=data.phys.get(episodes.driver_of(data, episode_index), {}),
            key=str(episode_index),
            epi=episode_index,
            cut=fall_tick if is_cut else -1,
            ok=ok,
        )

    def inputs(self, episode: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        """Return (frame channels (ticks, channels), fill mask of the same shape, all False)."""
        channels = frame_channels(
            episode["frames"],
            include_commands=self.fc.use_cmd,
            include_physics=self.fc.physics,
            calibration=PhysicsCalibration.from_dict(episode["phys"]),
        )
        return channels, np.zeros(channels.shape, bool)


def packed_inputs(cfg: dict[str, Any]) -> tuple[Callable, list[str]]:
    """Return (build(episode) -> (inputs, fill mask), input names): frame and Stage 2 groups."""
    feature_config = features.FeatureConfig.from_dict(cfg.get("features"))
    feature_builder = features.FeatureBuilder(feature_config)
    include_frame = bool(cfg.get("frame", True))
    include_features = feature_config.size() > 0
    if not include_frame and not include_features:
        raise ValueError("no inputs: frame is off and no features group is on")

    def build(episode: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        frames = features.hold_last(episode["frames"])
        parts, fills = [], []
        if include_frame:
            parts.append(frames)
            fills.append(np.zeros(frames.shape, bool))
        if include_features:
            # Use nominal robot calibration, independent of the collection driver.
            values, fill = feature_builder.batch(frames)
            parts.append(values)
            fills.append(np.asarray(fill, bool))
        return np.concatenate(parts, 1), np.concatenate(fills, 1)

    names = (features.frame_channel_names() if include_frame else []) + feature_config.names()
    return build, names

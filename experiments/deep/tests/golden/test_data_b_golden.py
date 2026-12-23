"""Byte fingerprints for the collect-to-training data pipeline."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from deep.data import analysis, bundles, cleaning, episodes, labels, pack, sequence_bundles, split
from deep.data.pack import writer
from tests.data import test_s2data

GOLDEN_PATH = Path(__file__).with_name("data_b.json")
OLD_PACK_PATH = GOLDEN_PATH.with_name("data_b_pack")
HEAD_NAMES = ["vx", "grip", "motor", "use_FL_calf", "push_recent", "fall_h05", "fall_h10"]
ANALYSIS_HEAD_NAMES = ["vx", "payload", "grip", "motor", "push_recent", "fall_h05"]


def feature_config_roundtrip():
    legacy_config = {
        "n_raw": 6,
        "n_thin": 4,
        "thin_every": 3,
        "fades_s": [0.5, 1.5],
        "use_count": True,
        "use_mask": False,
        "fill": "copies",
        "use_cmd": False,
        "physics": True,
        "layers": ["F1", "F3"],
        "stride": 2,
        "drop_after_fall": False,
        "seen": "clean",
    }
    config = bundles.FeatureConfig.from_dict(legacy_config)
    defaults = bundles.FeatureConfig()
    return (
        config.to_dict() == legacy_config
        and bundles.FeatureConfig.from_dict(config.to_dict()) == config
        and bundles.FeatureConfig.from_dict(defaults.to_dict()) == defaults
    )


def array_fingerprint(values):
    return {
        "dtype": values.dtype.str,
        "shape": list(values.shape),
        "sha256": hashlib.sha256(values.tobytes()).hexdigest(),
    }


def json_fingerprint(value, root=None):
    serialized = json.dumps(value, sort_keys=True, default=lambda item: item.tolist())
    if root is not None:
        serialized = serialized.replace(str(root), "<scratch>")
    return hashlib.sha256(serialized.encode()).hexdigest()


def record_fingerprints(record):
    return {
        name: array_fingerprint(value) if isinstance(value, np.ndarray) else json_fingerprint(value)
        for name, value in record.items()
    }


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def archive_fingerprints(path):
    with np.load(path, allow_pickle=False) as archive:
        return record_fingerprints(dict(archive))


def shard_fingerprints(directory):
    manifest = read_json(directory / "manifest.json")
    return {
        "manifest": json_fingerprint(manifest),
        "verified": pack.verify(directory),
        "arrays": {
            name: array_fingerprint(np.load(directory / entry["file"], allow_pickle=False))
            for name, entry in manifest["files"].items()
        },
    }


def view_fingerprints(directory):
    result = {}
    for set_name in split.SETS:
        view = pack.open_packed(directory, sets=set_name)
        result[set_name] = {
            "mask": array_fingerprint(view.row_mask()),
            "data": record_fingerprints(vars(view.to_data())),
            "episodes": json_fingerprint(
                [record_fingerprints(episode) for episode in view.episodes()]
            ),
        }
    return result


def cleaning_fingerprints(fixture, view, output_dir):
    raw = cleaning.raw_checks(fixture["dirs"], split_json=fixture["split"])
    packed = cleaning.packed_checks(view)
    filter_values = cleaning.filters(view)
    cleaning.write(packed, output_dir / "checks")
    packed_details = {name: value for name, value in packed.items() if name != "_filters"}
    return {
        "raw": json_fingerprint(raw, output_dir),
        "packed": json_fingerprint(packed_details, output_dir),
        "filters": record_fingerprints(filter_values),
        "packed_filters": record_fingerprints(packed["_filters"]),
        "head_masks": json_fingerprint(cleaning.head_masks(view, packed, packed["_filters"])),
        "verdicts": [cleaning.verdict(raw), cleaning.verdict(packed)],
        "checks_json": json_fingerprint(read_json(output_dir / "checks" / "checks.json")),
        "masks_json": json_fingerprint(read_json(output_dir / "checks" / "masks.json")),
        "filters_npz": archive_fingerprints(output_dir / "checks" / "filters.npz"),
    }


def label_fingerprints(data):
    fingerprints = {}
    for mode in ("M1", "M2", "M3"):
        modes = {"grip": mode, "motor": mode}
        fingerprints[mode] = [
            array_fingerprint(labels.episode_labels(data, HEAD_NAMES, modes, rows=rows))
            for rows in (None, np.arange(len(data.t)) % 7 == 0)
        ]
    for name, index in [("fall", 0), ("blowup", 3), ("censored", 1)]:
        rows = data.epi == index
        truth, time_s = data.truth[rows], data.t[rows]
        tags, names = labels.event_tags(truth, time_s)
        fingerprints[name] = {
            "labels": array_fingerprint(labels.labels(truth, HEAD_NAMES)),
            "fall": array_fingerprint(labels.fall_within(truth, time_s, 0.5)),
            "fall_clock_from_truth": array_fingerprint(labels.fall_within(truth, None, 1.0)),
            "tags": array_fingerprint(tags),
            "names": names,
        }
    pushes = np.array([0, 1, 1, np.nan], dtype=np.float32)
    clock_s = np.array([0.0, 0.2, 1.0, 1.1], dtype=np.float32)
    fingerprints["push"] = [
        array_fingerprint(labels.push_label(pushes, clock_s, world))
        for world in (None, {"push_dv": 0, "start": 3}, {"push_dv": 0}, {"push_dv": 1})
    ]
    fingerprints["use"] = array_fingerprint(
        labels.use_label(np.array([0, 1, 2, 5, 6, np.nan], dtype=np.float32))
    )
    return fingerprints


def bundle_fingerprints(data):
    config = bundles.FeatureConfig()
    episode_ids = {0, 1, 3}
    modes = {"grip": "M2", "motor": "M3"}
    statistics = bundles.fill_stats(data, config, episode_ids)
    bundle = bundles.features(
        data,
        config,
        HEAD_NAMES,
        episode_ids,
        options=bundles.BundleOptions(modes=modes, statistics=statistics),
    )
    return {
        "fill_statistics": record_fingerprints(vars(statistics)),
        "features": record_fingerprints(vars(bundle)),
        "sequences": [
            [
                record_fingerprints(episode)
                for episode in sequence_bundles.sequences(
                    data,
                    config,
                    HEAD_NAMES,
                    episode_ids,
                    options=sequence_bundles.SequenceOptions(
                        modes=modes,
                        statistics=statistics,
                        max_ticks=52,
                        include_history=include_history,
                        score_stride=4,
                    ),
                )
            ]
            for include_history in (True, False)
        ],
    }


def analysis_fingerprints(view):
    data = view.to_data()
    speed_m_s = data.truth[:, 0]
    acf = analysis.ACF(1)
    for start, stop in episodes.episode_slices(data.epi):
        acf.add(speed_m_s[start:stop, None])
    values, correlation_steps = acf.result()
    return {
        "summary": json_fingerprint(
            analysis.summary(view, ANALYSIS_HEAD_NAMES, mi_rows=100, seed=9)
        ),
        "coverage": json_fingerprint(analysis.coverage(data.worlds, data.world_names)),
        "mi": json_fingerprint(analysis.mutual_info(speed_m_s, data.t)),
        "acf": array_fingerprint(values),
        "correlation_steps": json_fingerprint(correlation_steps),
        "icc": json_fingerprint(analysis.icc(speed_m_s, data.epi)),
    }


def cli_fingerprint(module_name, arguments, output_dir):
    result = subprocess.run(
        [sys.executable, "-m", f"deep.data.{module_name}", *map(str, arguments)],
        capture_output=True,
        text=True,
        check=False,
    )
    return {
        "exit_code": result.returncode,
        "stdout": json_fingerprint(result.stdout, output_dir),
        "stderr": json_fingerprint(result.stderr, output_dir),
    }


def capture(output_dir):
    with threadpool_limits(limits=1):
        fixture = test_s2data.build(output_dir)
        data = episodes.load(fixture["dirs"])
        view = pack.open_packed(fixture["pack"])
        return {
            "split": {
                "json": json_fingerprint(read_json(fixture["split"]), output_dir),
                "split_hash": fixture["sp"]["split_hash"],
            },
            "pack": shard_fingerprints(fixture["pack"]),
            "sealed": shard_fingerprints(fixture["pack"] / pack.SEALED),
            "view": view_fingerprints(fixture["pack"]),
            "cleaning": cleaning_fingerprints(fixture, view, output_dir),
            "episodes": {
                "load": record_fingerprints(vars(data)),
                "cache_key": episodes.cache_key(fixture["dirs"], {"stride": np.int64(4)}),
            },
            "labels": label_fingerprints(data),
            "bundles": bundle_fingerprints(data),
            "analysis": analysis_fingerprints(view),
            "validate": {
                "valid": cli_fingerprint("validate", [fixture["dirs"][0]], output_dir),
                "invalid": cli_fingerprint(
                    "validate", [*fixture["dirs"], "--count", 42], output_dir
                ),
                "falls_summary": cli_fingerprint(
                    "falls_summary", [fixture["dirs"][0], 30, 2], output_dir
                ),
            },
        }


def old_pack_fingerprints(directory):
    return {
        "pack": shard_fingerprints(directory),
        "sealed": shard_fingerprints(directory / pack.SEALED),
        "view": view_fingerprints(directory),
    }


def run(output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    expected = read_json(GOLDEN_PATH)
    with TemporaryDirectory(dir=output_dir) as temporary_directory:
        actual = capture(Path(temporary_directory))
    actual["old_pack"] = old_pack_fingerprints(OLD_PACK_PATH)
    checks = [
        (name, "pass" if expected.get(name) == actual.get(name) else "FAIL", "")
        for name in sorted(expected.keys() | actual.keys())
    ]
    checks.append(("legacy_feature_config", "pass" if feature_config_roundtrip() else "FAIL", ""))
    checks.append(
        ("short_world_row_raises", "pass" if is_short_world_row_rejected() else "FAIL", "")
    )
    return checks


def is_short_world_row_rejected():
    """Return whether packing rejects a worlds.npz row shorter than its declared names."""
    episode = dict(
        truth=np.zeros((2, 1)),
        t=np.zeros(2),
        seen=np.zeros((2, 1)),
        clean=np.zeros((2, 1)),
        sent=np.zeros((2, 1)),
        world={"driver": 0.0},
        world_row=np.array([0.0]),
        world_names=["driver", "mu"],
        driver_idx=0,
    )
    original_derived, original_event_tags = writer.derived, writer.labels.event_tags
    writer.derived = lambda *arguments: np.zeros((2, 0))
    writer.labels.event_tags = lambda *arguments: (np.zeros((2, 0)), [])
    try:
        writer._append_episode(None, episode, None, ["driver", "mu", "driver_local"])
    except IndexError:
        return True
    finally:
        writer.derived, writer.labels.event_tags = original_derived, original_event_tags
    return False

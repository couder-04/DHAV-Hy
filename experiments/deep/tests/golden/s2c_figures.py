"""Exercise all Stage 2 plots and capture numerical artist data at save time."""

import hashlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from matplotlib.figure import Figure

from deep.s2 import evaluation, plots


def _array_hash(values):
    array = np.ma.asarray(values)
    if array.dtype == object:
        array = array.astype(np.float64)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(str(array.shape).encode())
    digest.update(array.filled().tobytes())
    digest.update(np.ma.getmaskarray(array).tobytes())
    return digest.hexdigest()


def _axis_sources(axis):
    lines = [[_array_hash(line.get_xdata()), _array_hash(line.get_ydata())] for line in axis.lines]
    patches = [
        _array_hash(artist.get_patch_transform().transform(artist.get_path().vertices))
        for artist in axis.patches
    ]
    collections = [
        [
            _array_hash(collection.get_offsets()),
            [_array_hash(path.vertices) for path in collection.get_paths()],
        ]
        for collection in axis.collections
    ]
    images = [_array_hash(artist.get_array()) for artist in axis.images]
    return [lines, patches, collections, images]


def _multi_figure_calls(output_dir, report, data):
    study_dir = output_dir / "study"
    run_dir = study_dir / "runs" / "1_fades_small"
    run_dir.mkdir(parents=True, exist_ok=True)
    evaluation.save_report(report, run_dir / "report.json")
    worlds_dir = output_dir / "worlds"
    data_dir = output_dir / "data"
    history = [{"epoch": 0, "train": 1.0, "val": 1.2}, {"epoch": 1, "train": 0.8, "val": 0.9}]
    return {
        "worlds": (
            plots.plot_worlds(
                np.array([[5.0, 1.0, 1.0], [6.0, 0.9, 1.0], [7.0, 1.1, 1.0]]),
                ["v_max", "voltage", "kt"],
                {"drawn": 4, "kept": 3, "failed_by_check": {"one": 1}},
                worlds_dir,
            ),
            [
                "worlds/worlds_draws.png",
                "worlds/worlds_rejection.png",
                "worlds/commands_coverage.png",
            ],
        ),
        "data": (
            plots.plot_data(data, data_dir, ["vx", "contact_FL"]),
            [
                "data/data_truths.png",
                "data/data_speed.png",
                "data/data_events.png",
                "data/data_per_driver.png",
            ],
        ),
        "run": (
            plots.plot_run(report, history, output_dir),
            [
                "train_curve.png",
                "r2_per_guess.png",
                "coverage.png",
                "calibration.png",
                "r2_by_slice.png",
                "yes_no.png",
                "mixing.png",
                "memory_profile.png",
                "permutation.png",
            ],
        ),
        "study": (plots.plot_study(study_dir), ["study/figures/study_fades.png"]),
    }


def _job_figure_calls(output_dir):
    first = SimpleNamespace(key="K1", id="K1", needs=[], after=[])
    second = SimpleNamespace(key="K2[0]", id="K2", needs=["K1"], after=[])
    third = SimpleNamespace(key="K2[1]", id="K2", needs=[], after=["K1"])
    use = {
        "intervals": [(0, "K1", 0.0, 25.0, 0.5), (0, "K2[0]", 10.0, None, 0.5)],
        "n_gpus": 1,
        "used_card_s": 20,
        "wall_card_s": 25,
        "idle_card_s": {"waiting": 5},
    }
    telemetry = [
        {
            "source": "nvidia-smi",
            "gpu": 0,
            "t_s": 2,
            "util_pct": 90,
            "mem_used_mib": 250,
            "mem_total_mib": 500,
        }
    ]
    return {
        "job_graph": plots.plot_job_graph(
            [first, second, third],
            {"K1": "PASS", "K2[0]": "PASS", "K2[1]": "RUNNING"},
            output_dir / "job_graph.png",
        ),
        "gpu_timeline": plots.plot_gpu_timeline(use, output_dir / "gpu_timeline.png", telemetry),
        "gpu_hours": plots.plot_gpu_hours(use, output_dir / "gpu_hours.png"),
    }


def _comparison_figure_calls(output_dir, paired):
    path = output_dir
    return {
        "paired": plots.plot_compare(paired, "candidate", "rival", path / "paired.png"),
        "run_curves": plots.plot_run_curves(
            [
                {
                    "update": 1,
                    "loss": 0.6,
                    "lr": 0.02,
                    "grad_norm": 1.0,
                    "ups": 8,
                    "gain": {"vx": 0.3, "payload": 0.4},
                    "loss_parts": {"gauss": 0.5},
                }
            ],
            path / "run_curves.png",
            title="synthetic",
        ),
        "guess_arm_heat": plots.plot_guess_arm_heat(
            {"candidate": {"vx": 0.5}, "rival": {"payload": -0.3}},
            path / "guess_arm_heat.png",
            "Synthetic gain",
            {"candidate": {"vx": 0.04}},
        ),
        "gain_vs_time": plots.plot_gain_vs_time(
            {"amounts": {"candidate": [0.1, None], "rival": [-0.3, 0.2]}},
            [0, 3, 6],
            path / "gain_vs_time.png",
        ),
        "before_after": plots.plot_before_after(
            {"amounts": {"candidate": (0.1, 0.4), "rival": (None, -0.5)}},
            path / "before_after.png",
        ),
        "calibration_summary": plots.plot_calibration(
            {"candidate": {"cover1": 0.63, "cover95": 0.9, "slope": 0.9, "intercept": 0.1}},
            path / "calibration_summary.png",
        ),
        "probe_retention": plots.plot_probe_retention(
            {"candidate": {"rmse_4s": 0.15, "rmse_8s": 0.3, "nopulse_mu": 0.09}},
            path / "probe_retention.png",
        ),
        "ceilings": plots.plot_ceilings(
            {"vx": 0.9, "payload": 0.4},
            {"vx": {"gain": 0.7, "arm": "candidate"}},
            path / "ceilings.png",
        ),
        "seed_bars": plots.plot_seed_bars(
            {"amounts": {"candidate": [0.4, 0.5], "rival": [-0.05, None]}},
            path / "seed_bars.png",
        ),
        "theory_vs_outcome": plots.plot_theory_vs_outcome(
            [
                {
                    "arm": "candidate",
                    "group": "amounts",
                    "theory": "yes",
                    "outcome": "yes",
                    "reading": "strong",
                }
            ],
            path / "theory_vs_outcome.png",
        ),
    }


def figure_hashes(output_dir, report, paired, data):
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(exist_ok=True)
    original_save = Figure.savefig
    sources = {}

    def capture_save(figure, filename, *args, **kwargs):
        relative_path = Path(filename).relative_to(figure_dir).as_posix()
        sources[relative_path] = [_axis_sources(axis) for axis in figure.axes]
        return original_save(figure, filename, *args, **kwargs)

    with patch.object(Figure, "savefig", capture_save):
        multi_figure = _multi_figure_calls(figure_dir, report, data)
        single_figure = _job_figure_calls(figure_dir) | _comparison_figure_calls(figure_dir, paired)
    for name, path in single_figure.items():
        multi_figure[name] = ([path], [f"{name}.png"])
    expected_paths = set()
    for returned_paths, expected_names in multi_figure.values():
        names = [Path(path).relative_to(figure_dir).as_posix() for path in returned_paths]
        assert names == expected_names, (names, expected_names)
        expected_paths.update(expected_names)
    assert set(sources) == expected_paths
    assert {
        path.relative_to(figure_dir).as_posix() for path in figure_dir.rglob("*.png")
    } == expected_paths
    for filename, values in sources.items():
        # Dependency-independent bytes are the plotted values and saved tables.
        sources[filename] = hashlib.sha256(repr(values).encode()).hexdigest()
    sidecars = {
        path.relative_to(figure_dir).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in figure_dir.rglob("*")
        if path.suffix in {".csv", ".json"}
    }
    return sources | sidecars

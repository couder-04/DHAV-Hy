"""Plot collected truth, speed and event distributions."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from deep.data import episodes
from deep.data.episodes import Data
from deep.s2 import targets
from deep.s2.plots.style import OKABE_ITO, pyplot, save_figure


def plot_data(
    data: Data, output_dir: str | Path, guesses: Sequence[str] | None = None
) -> list[str]:
    """Plot truth and event summaries for a dataset and return PNG paths."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    names = guesses or [
        guess_name for guess_name in targets.DEFAULT_GUESSES if not guess_name.startswith("use_")
    ]
    column_count = 6
    figure, axes = pyplot.subplots(
        int(np.ceil(len(names) / column_count)),
        column_count,
        figsize=(2.2 * column_count, 1.6 * np.ceil(len(names) / column_count)),
    )
    for axis, guess_name in zip(axes.flat, names, strict=False):
        truths = data.truth[:, targets.RECORDED_COLUMN_BY_NAME[guess_name]]
        truths = truths[np.isfinite(truths)]
        axis.hist(
            truths,
            bins=30,
            color=(
                OKABE_ITO[0] if targets.HEAD_BY_NAME[guess_name].kind == "gauss" else OKABE_ITO[2]
            ),
        )
        axis.set_title(guess_name, fontsize=7)
        axis.tick_params(labelsize=6)
    for axis in list(axes.flat)[len(names) :]:
        axis.axis("off")
    paths = [save_figure(figure, output_dir / "data_truths.png")]
    figure, axis = pyplot.subplots(figsize=(4, 3.5))
    selected_rows = np.random.default_rng(0).choice(
        len(data.seen), min(20000, len(data.seen)), replace=False
    )
    axis.scatter(
        data.seen[selected_rows, 0],
        data.truth[selected_rows, targets.RECORDED_COLUMN_BY_NAME["vx"]],
        s=2,
        alpha=0.2,
        color=OKABE_ITO[0],
    )
    axis.plot([-2, 8], [-2, 8], color=OKABE_ITO[7], lw=1)
    axis.set_xlabel("commanded vx in the frame (m/s)")
    axis.set_ylabel("true vx (m/s)")
    axis.set_title("Speed reached vs commanded")
    paths.append(save_figure(figure, output_dir / "data_speed.png"))
    rows = []
    for start_row, stop_row in episodes.episode_slices(data.epi):
        episode_truths = data.truth[start_row:stop_row]
        rows.append(
            [
                episode_truths[:, targets.RECORDED_COLUMN_BY_NAME[event_name]].max()
                for event_name in (
                    "fall",
                    "leg_hit",
                    "event_slip",
                    "event_saturation",
                    "push_recent",
                )
            ]
        )
    event_table = np.array(rows)
    figure, axis = pyplot.subplots(figsize=(5, 2.5))
    labels = ["fall", "leg hit", "slip seen", "saturation seen", "push"]
    axis.bar(labels, event_table.mean(0), color=OKABE_ITO[3])
    axis.set_ylabel("share of episodes")
    axis.set_title(f"Events per episode ({len(rows)} episodes)")
    paths.append(save_figure(figure, output_dir / "data_events.png"))
    # per driver: does each driver hold up on the worlds it gets? (driver qualification)
    drivers = np.array(
        [
            episodes.world_of(data, int(data.epi[start_row])).get("driver", 0)
            for start_row, _ in episodes.episode_slices(data.epi)
        ]
    )
    top_speeds_m_s = np.array(
        [
            np.nanmax(np.abs(data.truth[start_row:stop_row, targets.RECORDED_COLUMN_BY_NAME["vx"]]))
            for start_row, stop_row in episodes.episode_slices(data.epi)
        ]
    )
    driver_indices = np.unique(drivers)
    figure, axes = pyplot.subplots(1, 2, figsize=(8, 2.8))
    axes[0].bar(
        [str(int(driver_index)) for driver_index in driver_indices],
        [event_table[drivers == driver_index, 0].mean() for driver_index in driver_indices],
        color=OKABE_ITO[3],
    )
    axes[0].set_xlabel("driver index")
    axes[0].set_ylabel("share of episodes with a fall")
    axes[1].bar(
        [str(int(driver_index)) for driver_index in driver_indices],
        [np.median(top_speeds_m_s[drivers == driver_index]) for driver_index in driver_indices],
        color=OKABE_ITO[0],
    )
    axes[1].set_xlabel("driver index")
    axes[1].set_ylabel("median top |vx| (m/s)")
    figure.suptitle("Per driver: falls and speed reached")
    paths.append(save_figure(figure, output_dir / "data_per_driver.png"))
    return paths

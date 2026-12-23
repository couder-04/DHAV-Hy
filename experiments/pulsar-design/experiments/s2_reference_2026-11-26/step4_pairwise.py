"""Paired gain differences against h1 and the overall best head arm."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from deep.training.prediction import PRED_SETS

from reference_output import write_csv, write_summary
from repredict import ARMS
from step4_bootstrap import DRAWS, interval_columns, ratio, weights


@dataclass(frozen=True)
class EpisodeLayout:
    """Stable episode and head/slice axes shared by paired checkpoints."""

    keys: np.ndarray
    heads: np.ndarray
    families: np.ndarray
    names: np.ndarray
    counts: np.ndarray

    def same_as(self, other: "EpisodeLayout") -> bool:
        """Check identical episodes, cells and finite-label counts."""
        return all(
            np.array_equal(getattr(self, field), getattr(other, field))
            for field in ("keys", "heads", "families", "names", "counts")
        )


def _gain_draws(paths: dict[str, Path], split: str) -> tuple[EpisodeLayout, np.ndarray, np.ndarray]:
    layout = None
    counts = bootstrap = draw_counts = None
    point = []
    draws = []
    for path in paths.values():
        with np.load(path / f"{split}_episode_sums.npz", allow_pickle=False) as archive:
            current = EpisodeLayout(
                *(archive[name] for name in ("keys", "heads", "families", "slices", "n_ticks"))
            )
            if layout is None:
                layout = current
                bootstrap = weights(len(layout.keys))
                counts = layout.counts.sum(0)
                draw_counts = bootstrap @ layout.counts.astype(np.float64)
            elif not layout.same_as(current):
                raise ValueError(f"{path}: episode keys, slice cells or tick counts differ")
            gains = archive["gain_sum"]
        assert counts is not None and bootstrap is not None and draw_counts is not None
        point.append(ratio(gains.sum(0), counts))
        draws.append(ratio(bootstrap @ gains, draw_counts))
    if layout is None:
        raise ValueError("No completed runs for paired scoring")
    return layout, np.asarray(point), np.asarray(draws)


def _best_by_head(layout: EpisodeLayout, point: np.ndarray) -> dict[str, int]:
    best = {}
    for index in np.flatnonzero(layout.families == "overall"):
        values = point[:, index]
        if np.isfinite(values).any():
            best[layout.heads[index]] = int(np.nanargmin(values))
    return best


def _pairwise_rows(
    paths: dict[str, Path],
    seed: int,
    split: str,
) -> list[dict]:
    layout, point, draws = _gain_draws(paths, split)
    arms = list(paths)
    best = _best_by_head(layout, point) if set(arms) == set(ARMS) else {}
    h1 = arms.index("h1") if "h1" in arms else None
    rows = []
    for column, (head, family, name) in enumerate(zip(layout.heads, layout.families, layout.names)):
        for reference, reference_index in (("h1", h1), ("best", best.get(head))):
            if reference_index is None:
                continue
            delta = point[:, column] - point[reference_index, column]
            draw_delta = draws[:, :, column] - draws[reference_index, :, column]
            for index, arm in enumerate(arms):
                sample = draw_delta[index]
                finite = sample[np.isfinite(sample)]
                se = float(finite.std(ddof=1)) if len(finite) > 1 else np.nan
                rows.append(
                    dict(
                        arm=arm,
                        seed=seed,
                        split=split,
                        head=head,
                        family=family,
                        slice=name,
                        reference=reference,
                        reference_arm=arms[reference_index],
                        n_episodes=int(np.count_nonzero(layout.counts[:, column])),
                        n_ticks=int(layout.counts[:, column].sum()),
                        delta_nats=delta[index],
                        bootstrap_se_nats=se,
                        defined_draws=len(finite),
                        seed_win=bool(np.isfinite(se) and delta[index] < -2 * se),
                        **interval_columns(sample, "delta_nats"),
                    )
                )
    return rows


def write_pairwise(directory: Path, selected_runs: list[str] | tuple[str, ...]) -> None:
    """Write seed-level paired contrasts and the strict three-seed decision."""
    paths_by_seed: dict[int, dict[str, Path]] = {}
    screen = None
    for name in selected_runs:
        arm, seed_text = name.rsplit("_s", 1)
        path = directory / name
        with (path / "repredict_summary.json").open(encoding="utf-8") as file:
            meta = json.load(file)
        row_screen = (meta["split_hash"], meta["folders"], meta["full_screen"])
        if screen is None:
            screen = row_screen
        elif row_screen != screen:
            raise ValueError(f"{path}: folder selection differs from other paired runs")
        paths_by_seed.setdefault(int(seed_text), {})[arm] = path
    rows = []
    for seed, paths in sorted(paths_by_seed.items()):
        if "h1" in paths and len(paths) > 1:
            for split in PRED_SETS:
                rows.extend(_pairwise_rows(paths, seed, split))
    if not rows:
        return
    write_csv(directory / "pairwise.csv", rows)
    write_csv(directory / "wins.csv", _win_rows(rows, full_screen=bool(screen and screen[2])))
    write_summary(
        directory,
        "pairwise",
        {},
        runs=list(selected_runs),
        bootstrap_draws=DRAWS,
        best_reference="minimum overall gain per split, seed and head",
    )


def _win_rows(rows: list[dict], *, full_screen: bool) -> list[dict]:
    identity_fields = ("arm", "split", "head", "family", "slice", "reference")
    groups: dict[tuple, dict[int, dict]] = {}
    for row in rows:
        key = tuple(row[field] for field in identity_fields)
        groups.setdefault(key, {})[row["seed"]] = row
    results = []
    for key, seeds in groups.items():
        eligible = (
            full_screen
            and set(seeds) == {0, 1, 2}
            and all(
                np.isfinite(row["delta_nats"]) and np.isfinite(row["bootstrap_se_nats"])
                for row in seeds.values()
            )
        )
        results.append(
            dict(
                zip(identity_fields, key),
                seeds_present=len(seeds),
                all_three_seeds_win=(
                    all(row["seed_win"] for row in seeds.values()) if eligible else None
                ),
            )
        )
    return results

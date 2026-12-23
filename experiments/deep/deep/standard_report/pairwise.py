"""Pair each switch with its configured base on the same seed and episodes."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from deep.standard_report.bootstrap import interval_columns, ratio, weights
from deep.standard_report.tables_io import write_csv

ROUND_SEEDS = frozenset((0, 1, 2))
LAYOUT_FIELDS = ("keys", "heads", "families", "slices", "n_ticks")
WIN_FIELDS = ("arm", "reference_arm", "split", "head", "family", "slice")


@dataclass(frozen=True)
class RunScores:
    """One scored run, its split provenance and directory of additive statistics."""

    directory: Path
    summary: dict


def compare_episodes(switch_path: Path, base_path: Path) -> list[dict]:
    """Compute gain deltas and shared episode-bootstrap SE for each matched cell."""
    with (
        np.load(switch_path, allow_pickle=False) as switch,
        np.load(base_path, allow_pickle=False) as base,
    ):
        for name in LAYOUT_FIELDS:
            if not np.array_equal(switch[name], base[name]):
                raise ValueError(f"{switch_path} and {base_path}: {name} differs")
        counts = switch["n_ticks"].astype(np.float64)
        differences = switch["gain_sum"] - base["gain_sum"]
        cells = [switch[name] for name in LAYOUT_FIELDS[1:-1]]
    bootstrap = weights(len(counts))
    tick_totals = counts.sum(0)
    deltas = ratio(differences.sum(0), tick_totals)
    samples = ratio(bootstrap @ differences, bootstrap @ counts)
    rows = []
    for index, (head, family, name) in enumerate(zip(*cells, strict=True)):
        sample = samples[:, index]
        finite = sample[np.isfinite(sample)]
        standard_error = finite.std(ddof=1) if len(finite) > 1 else np.nan
        rows.append(
            dict(
                head=head,
                family=family,
                slice=name,
                n_episodes=np.count_nonzero(counts[:, index]),
                n_ticks=int(tick_totals[index]),
                delta_nats=deltas[index],
                bootstrap_se_nats=standard_error,
                defined_draws=len(finite),
                seed_win=bool(np.isfinite(standard_error) and deltas[index] < -2 * standard_error),
                **interval_columns(finite, "delta_nats"),
            )
        )
    return rows


def win_rows(rows: list[dict]) -> list[dict]:
    """Return the strict three-seed decision for each eligible contrast."""
    groups: dict[tuple, dict[int, dict]] = {}
    for row in rows:
        identity = tuple(row[field] for field in WIN_FIELDS)
        groups.setdefault(identity, {})[row["seed"]] = row
    results = []
    for identity, seeds in groups.items():
        eligible = seeds.keys() == ROUND_SEEDS and all(
            row["is_full"]
            and np.isfinite(row["delta_nats"])
            and np.isfinite(row["bootstrap_se_nats"])
            for row in seeds.values()
        )
        results.append(
            {
                **dict(zip(WIN_FIELDS, identity, strict=True)),
                "seeds_present": len(seeds),
                "all_three_seeds_win": (
                    all(row["seed_win"] for row in seeds.values()) if eligible else None
                ),
            }
        )
    return results


def write_pairwise(out_dir: Path, runs: list[RunScores], bases: Mapping[str, str]) -> None:
    """Compare configured arms and write seed-level differences and three-seed wins."""
    index = _pair_index(runs, bases)
    rows = []
    for (arm, seed), switch in sorted(index.items(), key=lambda item: item[1].directory.name):
        base_arm = bases.get(arm)
        base = index.get((base_arm, seed))
        if base is None or seed is None:
            continue
        summary = switch.summary
        if any(summary[name] != base.summary[name] for name in ("split_hash", "folders")):
            raise ValueError(f"{arm}_s{seed} and {base_arm}_s{seed}: split provenance differs")
        for split in summary["sets"]:
            if split not in base.summary["sets"]:
                continue
            filename = f"{split}_episode_sums.npz"
            rows.extend(
                dict(
                    arm=arm,
                    reference_arm=base_arm,
                    seed=seed,
                    split=split,
                    is_full=summary["full_screen"] and base.summary["full_screen"],
                    **row,
                )
                for row in compare_episodes(switch.directory / filename, base.directory / filename)
            )
    write_csv(out_dir / "pairwise.csv", rows)
    write_csv(out_dir / "wins.csv", win_rows(rows))


def graph_bases(runs: list[RunScores]) -> dict[str, str]:
    """Map each graph switch to its own unswitched arm."""
    return {
        f"{run.summary['arm']}/{run.summary['switch']}": run.summary["arm"]
        for run in runs
        if run.summary.get("variant") == "switch" and run.summary.get("switch")
    }


def _pair_index(runs: list[RunScores], bases: Mapping[str, str]) -> dict:
    selected_arms = set(bases) | set(bases.values())
    index = {}
    for run in runs:
        arm, seed = run.summary["arm"], run.summary["seed"]
        variant = run.summary.get("variant")
        if variant == "switch":
            arm = f"{arm}/{run.summary['switch']}"
        elif variant not in (None, "e1"):
            continue
        if arm not in selected_arms or seed is None:
            continue
        if (arm, seed) in index:
            raise ValueError(f"Pairwise scoring found multiple runs for {arm} seed {seed}")
        index[arm, seed] = run
    return index

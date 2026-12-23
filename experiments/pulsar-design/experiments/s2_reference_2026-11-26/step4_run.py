"""Run bounded CPU batches and publish Step 4 outputs after validation."""

import json
from argparse import Namespace
from copy import deepcopy
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from deep.training.prediction import PRED_SETS

from reference_data import EXPECTED, Source
from reference_output import write_summary
from repredict import FIT_SET, RUNS_ROOT, Run, batches
from slices_score import SliceScorer, write_scores
from step4_calibration import Calibration, compare, fit_gain, fit_keys, fit_totals
from step4_pairwise import write_pairwise

VALIDATION_SETS = (FIT_SET, *PRED_SETS)
FIT_COUNTS = {"episodes": 2103, "rows": 965454}


def _empty_counts() -> dict:
    return {split: {"episodes": 0, "rows": 0} for split in VALIDATION_SETS}


def _verify_screen(
    run: Run,
    calibration: dict,
    counts: dict,
    subset_keys: list[str],
    totals: np.ndarray,
    keys: set[str],
) -> dict:
    if counts != {FIT_SET: FIT_COUNTS, **EXPECTED}:
        raise ValueError(f"{run.name}: validation counts disagree with the screen: {counts}")
    if sorted(subset_keys) != sorted(keys):
        raise ValueError(f"{run.name}: could not recover the fit subset")
    comparisons = {}
    comparisons["calibration"], errors = compare(calibration, run.calibration)
    print(f"{run.name} calibration max difference {comparisons['calibration']}", flush=True)
    if errors:
        raise ValueError(f"{run.name}: calibration mismatch ({len(errors)} fields): {errors[:10]}")
    if run.last_metrics["update"] == run.done["updates"]:
        comparisons["fit_gain"], errors = compare(
            fit_gain(run, totals), run.last_metrics["head_gain"], gain=True
        )
        print(f"{run.name} fit gain max difference {comparisons['fit_gain']}", flush=True)
        if errors:
            raise ValueError(f"{run.name}: fit gain mismatch: {errors[:10]}")
    else:
        comparisons["fit_gain"] = {"status": "last metrics update differs from checkpoint"}
    return comparisons


def score_runs(source: Source, args: Namespace) -> None:
    """Process selected checkpoints one at a time."""
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.runs:
        _score_run(source, args, Run(RUNS_ROOT / name, source, args.prior))
    if not args.check_only:
        write_pairwise(args.out, args.runs)


def _score_run(source: Source, args: Namespace, run: Run) -> None:
    calibration = Calibration(run)
    keys = set(fit_keys(source.manifest["set_of"]))
    subset = []
    scorers = {} if args.check_only else {name: SliceScorer(run) for name in PRED_SETS}
    counts = _empty_counts()
    started = perf_counter()
    batch_size = run.batch_size(args.batch)
    for batch_index, batch in enumerate(batches(source.episodes(VALIDATION_SETS), batch_size)):
        should_score = bool(scorers) and any(episode.set_name in scorers for episode in batch)
        if batch_index == 0:
            difference = run.verify_forward(batch[: min(4, len(batch))])
            print(
                f"{run.name} first batch versus trainer max difference {difference:g}", flush=True
            )
        subset.extend(deepcopy(episode) for episode in batch if episode.raw["key"] in keys)
        for rows in run.predict(batch, score=should_score):
            split = rows.episode.set_name
            counts[split]["episodes"] += 1
            counts[split]["rows"] += len(rows.ticks)
            calibration.add(rows)
            if split in scorers:
                scorers[split].add(rows)
    totals = fit_totals(run, subset)
    subset_keys = [episode.raw["key"] for episode in subset]
    if args.check_only:
        _finish(
            source,
            args.out,
            run,
            calibration,
            counts,
            totals,
            subset_keys,
            perf_counter() - started,
        )
        return
    with TemporaryDirectory(prefix=f".{run.name}_", dir=args.out) as path:
        temporary = Path(path)
        _finish(
            source,
            temporary,
            run,
            calibration,
            counts,
            totals,
            subset_keys,
            perf_counter() - started,
        )
        write_scores(temporary, scorers, run)
        directory = args.out / run.name
        directory.mkdir(exist_ok=True)
        summary = temporary / f"{run.name}_repredict_summary.json"
        completion = directory / "repredict_summary.json"
        completion.unlink(missing_ok=True)
        for artifact in sorted(temporary.iterdir()):
            if artifact != summary:
                artifact.replace(directory / artifact.name)
        summary.replace(completion)
    print(f"{run.name} finished scoring in {perf_counter() - started:.1f}s", flush=True)


def _finish(
    source: Source,
    out: Path,
    run: Run,
    calibration: Calibration,
    counts: dict,
    totals: np.ndarray,
    subset_keys: list[str],
    elapsed_s: float,
) -> None:
    local = calibration.report()
    comparisons = {"status": "partial folders; full screen comparison requires all folders"}
    if source.is_full:
        keys = set(fit_keys(source.manifest["set_of"]))
        comparisons = _verify_screen(run, local, counts, subset_keys, totals, keys)
    print(f"{run.name} {counts}; {elapsed_s:.1f}s; {comparisons}", flush=True)
    write_summary(
        out,
        f"{run.name}_repredict",
        {"counts": counts},
        run=run.name,
        checkpoint_sha256=run.done["files"]["checkpoint/final.pt"],
        split_hash=source.manifest["split_hash"],
        folders=list(source.directories),
        full_screen=source.is_full,
        calibration=local,
        totals=calibration.snapshot(),
        fit_totals=totals.tolist(),
        fit_keys=subset_keys,
        comparisons=comparisons,
        elapsed_s=elapsed_s,
    )


def merge_checks(source: Source, args: Namespace) -> None:
    """Validate a full screen from disjoint calibration-only folder shards."""
    if not source.is_full or len(args.runs) != 1:
        raise ValueError("--merge-check requires the full split and one --runs argument")
    run = Run(RUNS_ROOT / args.runs[0], source, args.prior)
    calibration = Calibration(run)
    counts = _empty_counts()
    totals = np.zeros((3, len(run.guesses)))
    folders: set[str] = set()
    keys = []
    elapsed_s = 0.0
    for path in args.merge_check:
        with path.open(encoding="utf-8") as file:
            shard = json.load(file)
        if (
            shard["run"] != run.name
            or shard["split_hash"] != source.manifest["split_hash"]
            or shard["checkpoint_sha256"] != run.done["files"]["checkpoint/final.pt"]
            or folders.intersection(shard["folders"])
        ):
            raise ValueError(f"{path}: shard identity differs or folders overlap")
        folders.update(shard["folders"])
        keys.extend(shard["fit_keys"])
        calibration.merge(shard["totals"])
        totals += shard["fit_totals"]
        elapsed_s += shard["elapsed_s"]
        for split, fields in counts.items():
            for field in fields:
                fields[field] += shard["counts"][split][field]
    if folders != source.directories.keys():
        raise ValueError(f"Calibration shards do not cover the split: {folders}")
    args.out.mkdir(parents=True, exist_ok=True)
    _finish(source, args.out, run, calibration, counts, totals, keys, elapsed_s)


def estimate(source: Source, args: Namespace) -> None:
    """Estimate the screen runtime from CPU forward samples."""
    selected_arms = {name.rsplit("_s", 1)[0]: name for name in reversed(args.runs)}
    started = perf_counter()
    episodes = list(islice(source.episodes(VALIDATION_SETS), args.batch))
    if not episodes:
        raise ValueError("No validation episodes in timing sample")
    load_s = perf_counter() - started
    full_episodes = sum(counts["episodes"] for counts in (FIT_COUNTS, *EXPECTED.values()))
    io_s = load_s * full_episodes / len(episodes)
    estimates = {}
    for arm, name in selected_arms.items():
        run = Run(RUNS_ROOT / name, source, args.prior)
        size = run.batch_size(args.batch)
        sample = episodes[:size]
        started = perf_counter()
        rows = list(run.predict(sample, score=True))
        forward_s = perf_counter() - started
        scored_ticks = sum(len(item.ticks) for item in rows)
        predicted_s = forward_s * (full_episodes + 64) / len(sample)
        run_s = predicted_s + io_s
        estimates[arm] = {
            "sample_run": name,
            "sample_episodes": len(sample),
            "sample_scored_ticks": scored_ticks,
            "sample_forward_s": forward_s,
            "extrapolated_forward_s": predicted_s,
            "estimated_run_s": run_s,
        }
        print(
            f"{name}: {forward_s:.3f}s for {len(sample)} episodes; "
            f"estimated prediction + loading {run_s / 60:.1f} min/run",
            flush=True,
        )
    total_s = sum(estimates[name.rsplit("_s", 1)[0]]["estimated_run_s"] for name in args.runs)
    print(
        f"Estimated prediction + loading for {len(args.runs)} runs: {total_s / 3600:.2f} h; "
        "slice, event, bootstrap and write time is additional",
        flush=True,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    write_summary(
        args.out,
        "estimate",
        {},
        folders=list(source.directories),
        threads=args.threads,
        estimated_loading_s_per_run=io_s,
        estimated_total_s=total_s,
        run_count=len(args.runs),
        arms=estimates,
    )

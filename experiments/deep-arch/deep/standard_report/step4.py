"""Write one run's Step 4 scores and episode sums.

Checkpoint inference holds one padded batch plus the trainer fit subset. Slice
scoring holds per-episode sums and Bernoulli scores for each active split.
For legacy CPU inference, attention batch caps bound the padded activations.
The one-folder h1 smoke used about 17 seconds and 820 MiB on a CPU thread.
"""

from dataclasses import dataclass
from pathlib import Path

from deep.standard_report.checkpoint_scoring import CheckpointScoring
from deep.standard_report.delay_diagnostic import DelayDiagnostic, floor_rows
from deep.standard_report.episode_source import EpisodeSource, head_indices
from deep.standard_report.fall_tables import FallTables
from deep.standard_report.independent_prior import independent_heads
from deep.standard_report.prediction_rows import ScoreHeads
from deep.standard_report.prior_model import Prior, fit_prior_scalers, load_prior
from deep.standard_report.repredict import CheckpointOptions, CheckpointRun
from deep.standard_report.run_tables import network_and_seed
from deep.standard_report.saved_predictions import saved_rows
from deep.standard_report.slices_score import SliceScorer
from deep.standard_report.spike_scoring import checkpoint_spike_layout, load_prediction_checkpoint
from deep.standard_report.state_norm import PERCENTILES, StateNorm
from deep.standard_report.tables_io import read_json, write_csv, write_summary
from deep.training.prediction import PRED_SETS

SCORE_TABLES = ("slices_score.csv", "events_score.csv", "event_windows.csv", "state_norm.csv")


@dataclass(frozen=True)
class ScoreOptions:
    """Inference options and an optional independent training-prior CSV."""

    checkpoint: CheckpointOptions = CheckpointOptions()
    prior_path: Path | None = None
    state_percentiles: tuple[float, ...] = PERCENTILES
    sigma_floor_diagnostic: bool = False
    is_independent_fit_prior: bool = False


@dataclass(frozen=True)
class RunScoreTables:
    """Prediction input and per-run score table destinations."""

    run_dir: Path
    out_dir: Path
    falls: FallTables


def prediction_splits() -> tuple[str, ...]:
    """Return ordinary and stitched validation prediction file prefixes."""
    return (*PRED_SETS, *(f"{split}_stitched" for split in PRED_SETS))


def _prior(source: EpisodeSource, guesses: list[str], path: Path | None) -> Prior:
    if path is not None:
        return load_prior(path, guesses)
    return Prior(guesses, fit_prior_scalers(source, guesses))


def _collect_saved(
    tables: RunScoreTables,
    split: str,
    source: EpisodeSource,
    heads: ScoreHeads,
    options: ScoreOptions,
) -> tuple:
    is_stitched = split.endswith("_stitched")
    scorer = SliceScorer(heads, is_stitched=is_stitched)
    norm = StateNorm(options.state_percentiles) if is_stitched else None
    for rows in saved_rows(tables.run_dir, split, source, heads):
        scorer.add(rows)
        tables.falls.add(split, rows)
        if norm is not None and rows.stitched is not None:
            norm.add(rows.stitched)
    return (*scorer.results(tables.out_dir, split), norm.results() if norm is not None else [])


def _collect_checkpoint(
    tables: RunScoreTables,
    source: EpisodeSource,
    heads: ScoreHeads,
    missing_splits: set[str],
    options: ScoreOptions,
) -> tuple[dict, dict]:
    checkpoint = CheckpointRun(tables.run_dir, heads.prior, options.checkpoint)
    if options.is_independent_fit_prior:
        checkpoint.heads = independent_heads(checkpoint.heads, source, checkpoint.modes)
    scoring = CheckpointScoring(
        source,
        checkpoint,
        is_floor_counted=options.sigma_floor_diagnostic,
        is_independent_fit_prior=options.is_independent_fit_prior,
    )
    scorers = {split: SliceScorer(checkpoint.heads) for split in missing_splits}
    delay = (
        DelayDiagnostic(checkpoint.model.config) if options.checkpoint.is_delay_diagnostic else None
    )
    for rows in scoring.rows(missing_splits):
        split = rows.episode.set_name
        scorers[split].add(rows)
        tables.falls.add(split, rows)
        if delay is not None:
            delay.add(rows)
    if delay is not None:
        delay.write(tables.out_dir)
    if options.checkpoint.best_checkpoint is not None:
        write_csv(
            tables.out_dir / "floor_occupancy.csv",
            floor_rows(scoring.diagnostics.get("sigma_floor", {})),
        )
    scores = {
        split: (*scorer.results(tables.out_dir, split), []) for split, scorer in scorers.items()
    }
    return scores, scoring.diagnostics


def _collect_predictions(
    tables: RunScoreTables,
    source: EpisodeSource,
    heads: ScoreHeads,
    options: ScoreOptions,
    done: dict,
) -> tuple[dict, dict]:
    by_split, diagnostics = {}, {}
    if options.checkpoint.best_checkpoint is not None:
        return _collect_checkpoint(tables, source, heads, set(PRED_SETS), options)
    available = done.get("sets") or {}
    missing = {
        split
        for split in PRED_SETS
        if not (tables.run_dir / f"{split}_pred.npz").is_file()
        and (split not in available or (available[split].get("rows") or 0) > 0)
    }
    if (missing or options.sigma_floor_diagnostic or options.is_independent_fit_prior) and (
        tables.run_dir / "checkpoint" / "final.pt"
    ).is_file():
        by_split, diagnostics = _collect_checkpoint(tables, source, heads, missing, options)
    elif options.sigma_floor_diagnostic:
        raise FileNotFoundError(tables.run_dir / "checkpoint" / "final.pt")
    if options.is_independent_fit_prior and heads.spike is not None:
        heads = independent_heads(heads, source, None)
    for split in prediction_splits():
        if (tables.run_dir / f"{split}_pred.npz").is_file():
            by_split[split] = _collect_saved(tables, split, source, heads, options)
    return by_split, diagnostics


def score_run(
    run_dir: Path,
    out_dir: Path,
    source: EpisodeSource,
    options: ScoreOptions,
    *,
    prior_cache: dict[tuple[str, ...], Prior] | None = None,
) -> dict:
    """Score eligible validation sets, preferring the trainer's saved prediction archives."""
    done = read_json(run_dir / "DONE.json")
    if done.get("split") and done["split"] != source.manifest["split_hash"]:
        raise ValueError(f"{run_dir}: split differs from DONE.json")
    guesses = done["guesses"]
    priors = {} if prior_cache is None else prior_cache
    key = tuple(guesses)
    if key not in priors:
        priors[key] = _prior(source, guesses, options.prior_path)
    checkpoint = load_prediction_checkpoint(run_dir)
    spike = quantile = None
    if checkpoint is not None:
        spike = checkpoint_spike_layout(checkpoint, head_indices(guesses, "gauss"))
        quantile = checkpoint["cfg"].get("extra", {}).get("grip_quantile")
    heads = ScoreHeads(guesses, priors[key], spike, quantile)
    tables = RunScoreTables(run_dir, out_dir, FallTables(heads))
    out_dir.mkdir(parents=True, exist_ok=True)
    by_split, diagnostics = _collect_predictions(tables, source, heads, options, done)
    run_name = done.get("name") or run_dir.name
    arm, seed = network_and_seed(run_name, done)
    identity = dict(arm=arm, seed=seed, run=run_name)
    for index, table in enumerate(SCORE_TABLES):
        rows = [
            {**identity, "split": split, **row}
            for split in prediction_splits()
            if split in by_split
            for row in by_split[split][index]
        ]
        write_csv(out_dir / table, rows)
    tables.falls.write(out_dir, identity)
    summary = dict(
        split_hash=source.manifest["split_hash"],
        folders=list(source.directories),
        full_screen=source.is_full,
        sets=list(by_split),
        **identity,
        **diagnostics,
    )
    write_summary(out_dir, "repredict", summary)
    return summary

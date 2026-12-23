"""Summarize supervised train labels and audit the raw period and mass metadata."""

from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from deep.s0.physics import ROBOT_MASS_KG
from deep.s2.targets import HEAD_BY_NAME

from reference_data import ACTIVE_SETS, STATS_HEADS, Episode, Source, arguments
from reference_output import csv_row, make_writer, write_csv, write_summary

SPECIAL_SPIKES = {"payload": "zero kg", "stickiness": "zero N"}
MASS_TOLERANCE_KG = 5.0
PERIOD_TOLERANCE_S = 1e-6
AUDIT_SETS = (*ACTIVE_SETS, "test")


def head_stats(head: str, path: Path, total: int) -> dict:
    """Read one finite float32 column and calculate exact percentiles and spike counts."""
    values = np.fromfile(path, dtype=np.float32)
    count = len(values)
    row = dict(
        head=head,
        kind=HEAD_BY_NAME[head].kind,
        n=count,
        n_rows=total,
        nan_share=(total - count) / total if total else None,
    )
    if not count:
        return row
    quantiles = np.percentile(values, [1, 50, 99])
    _, counts = np.unique(values, return_counts=True)
    mode_share = int(counts.max()) / count
    has_zero_spike = head in SPECIAL_SPIKES
    row.update(
        mean=float(values.mean(dtype=np.float64)),
        std=float(values.std(dtype=np.float64)),
        min=float(values.min()),
        p1=float(quantiles[0]),
        p50=float(quantiles[1]),
        p99=float(quantiles[2]),
        max=float(values.max()),
        mode_share=mode_share,
        spike_share=(1 - np.count_nonzero(values) / count) if has_zero_spike else mode_share,
        spike_at=SPECIAL_SPIKES.get(head, "most frequent finite value"),
    )
    if row["kind"] == "bern":
        row["positive_share"] = float(np.count_nonzero(values > 0.5) / count)
    return row


def audit_episode(episode: Episode, audit_heads: list[str]) -> dict:
    """Compare recorded tick duration and payload against sidecar metadata."""
    metadata = episode.raw["info"]
    tick_s, payload_kg = episode.get_labels(audit_heads).T
    period_s = float(metadata.get("period_s", np.nan))
    mass_kg = float(metadata.get("mass_kg", np.nan))
    requested_payload_kg = float(episode.raw["world"].get("payload_kg", np.nan))
    mass_offset_kg = mass_kg - ROBOT_MASS_KG - requested_payload_kg
    period_error_s = float(np.max(np.abs(tick_s.astype(np.float64) - period_s)))
    return {
        "episode": episode.raw["key"],
        "split": episode.set_name,
        "blowup": episode.blowup,
        "tick_count": len(tick_s),
        "tick_s": float(np.median(tick_s)),
        "period_s": period_s,
        "max_period_error_s": period_error_s,
        "period_mismatch": period_error_s > PERIOD_TOLERANCE_S,
        "payload_label_kg": float(np.median(payload_kg)),
        "world_payload_kg": requested_payload_kg,
        "deck_m": float(metadata.get("deck_m", np.nan)),
        "mass_kg": mass_kg,
        "mass_offset_kg": mass_offset_kg,
        "odd_mass": abs(mass_offset_kg) > MASS_TOLERANCE_KG,
    }


def stream_tables(source: Source, out: Path, scratch: Path) -> tuple[list[dict], dict]:
    """Write the episode audit and spool one finite train-label stream per head."""
    paths = [scratch / f"{head}.f32" for head in STATS_HEADS]
    total = 0
    summary = dict(odd_mass_episodes=0, period_mismatches=0, audited_episodes=0)
    with ExitStack() as stack:
        spools = [stack.enter_context(path.open("wb")) for path in paths]
        audit_file = stack.enter_context(
            (out / "label_stats_episodes.csv").open("w", newline="", encoding="utf-8")
        )
        writer = None
        for episode in source.episodes(AUDIT_SETS, count=True, include_dropped=True):
            audit = audit_episode(episode, ["tick_s", "payload"])
            if writer is None:
                writer = make_writer(audit_file, list(audit))
            writer.writerow(csv_row(audit))
            summary["odd_mass_episodes"] += int(audit["odd_mass"])
            summary["period_mismatches"] += int(audit["period_mismatch"])
            summary["audited_episodes"] += 1
            if episode.set_name == "train" and not episode.blowup:
                values = episode.get_labels(STATS_HEADS)[episode.mask].T
                total += values.shape[1]
                for spool, column in zip(spools, values, strict=True):
                    column[np.isfinite(column)].tofile(spool)
    return [
        head_stats(head, path, total) for head, path in zip(STATS_HEADS, paths, strict=True)
    ], summary


def main() -> None:
    """Run the train-head statistics and per-episode metadata audit."""
    args = arguments(__doc__)
    source = Source(args)
    with TemporaryDirectory(prefix=".label_stats-", dir=args.out) as scratch:
        rows, audit = stream_tables(source, args.out, Path(scratch))
    counts = source.summary()
    write_csv(args.out / "label_stats.csv", rows)
    write_summary(
        args.out,
        "label_stats",
        counts,
        **audit,
        period_error_tolerance_s=PERIOD_TOLERANCE_S,
        mass_offset_tolerance_kg=MASS_TOLERANCE_KG,
        payload_definition="Signed world payload_kg copied to each tick",
        mass_definition="MuJoCo total model mass includes massive terrain geoms",
    )


if __name__ == "__main__":
    main()

"""Table label_stats.csv: supervised train label statistics, plus an optional episode audit.

The audit (label_stats_episodes.csv) compares the recorded tick period and
payload against the sidecar metadata for every split episode, including
dropped train blow-ups.
"""

from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from deep.s0.physics import ROBOT_MASS_KG
from deep.s2.targets import HEAD_BY_NAME
from deep.standard_report.episode_source import ACTIVE_SETS, SCREEN_HEADS, Episode, EpisodeSource
from deep.standard_report.tables_io import csv_row, make_writer, write_csv, write_summary

STATS_HEADS = (
    SCREEN_HEADS
    + ["fall_h05", "fall_h10"]
    + ["grip_margin", "torque_headroom", "grip_bound", "motor_bound"]
)
SPECIAL_SPIKES = {"payload": "zero kg", "stickiness": "zero N"}
MASS_TOLERANCE_KG = 5.0
PERIOD_TOLERANCE_S = 1e-6
AUDIT_SETS = (*ACTIVE_SETS, "test")
PERCENTILES = (1, 50, 99)


def head_stats(head: str, spool_path: Path, row_count: int) -> dict:
    """Return one label_stats.csv row from a spool of finite float32 labels.

    Parameters
    ----------
    spool_path : Path
        Raw float32 file with the head's finite supervised train labels.
    row_count : int
        Supervised train rows, finite or not (the NaN share denominator).
    """
    values = np.fromfile(spool_path, dtype=np.float32)
    count = len(values)
    row = dict(
        head=head,
        kind=HEAD_BY_NAME[head].kind,
        n=count,
        n_rows=row_count,
        nan_share=(row_count - count) / row_count if row_count else None,
    )
    if not count:
        return row
    quantiles = np.percentile(values, PERCENTILES)
    _, value_counts = np.unique(values, return_counts=True)
    mode_share = int(value_counts.max()) / count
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


def audit_episode(episode: Episode) -> dict:
    """Return one label_stats_episodes.csv row: tick period and mass offsets of one episode."""
    metadata = episode.raw["info"]
    tick_s, payload_kg = episode.get_labels(["tick_s", "payload"]).T
    period_s = float(metadata.get("period_s", np.nan))
    mass_kg = float(metadata.get("mass_kg", np.nan))
    requested_payload_kg = float(episode.raw["world"].get("payload_kg", np.nan))
    mass_offset_kg = mass_kg - ROBOT_MASS_KG - requested_payload_kg
    period_error_s = float(np.max(np.abs(tick_s.astype(np.float64) - period_s)))
    return {
        "episode": episode.raw["key"],
        "split": episode.set_name,
        "blowup": episode.is_blowup,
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


def stream_tables(
    source: EpisodeSource, out_dir: Path, scratch_dir: Path, *, include_episodes: bool
) -> tuple[list[dict], dict]:
    """Spool finite train labels per head (and write the audit); return rows and audit counts."""
    spool_paths = [scratch_dir / f"{head}.f32" for head in STATS_HEADS]
    row_count = 0
    audit_counts = dict(odd_mass_episodes=0, period_mismatches=0, audited_episodes=0)
    sets = AUDIT_SETS if include_episodes else ("train",)
    with ExitStack() as stack:
        spools = [stack.enter_context(path.open("wb")) for path in spool_paths]
        writer = None
        if include_episodes:
            audit_path = out_dir / "label_stats_episodes.csv"
            audit_file = stack.enter_context(audit_path.open("w", newline="", encoding="utf-8"))
        for episode in source.episodes(sets, is_counting=True, include_dropped=include_episodes):
            if include_episodes:
                audit = audit_episode(episode)
                if writer is None:
                    writer = make_writer(audit_file, list(audit))
                writer.writerow(csv_row(audit))
                audit_counts["odd_mass_episodes"] += int(audit["odd_mass"])
                audit_counts["period_mismatches"] += int(audit["period_mismatch"])
                audit_counts["audited_episodes"] += 1
            if episode.set_name == "train" and not episode.is_blowup:
                values = episode.get_labels(STATS_HEADS)[episode.is_supervised].T
                row_count += values.shape[1]
                for spool, column in zip(spools, values, strict=True):
                    column[np.isfinite(column)].tofile(spool)
    rows = [
        head_stats(head, path, row_count)
        for head, path in zip(STATS_HEADS, spool_paths, strict=True)
    ]
    return rows, audit_counts


def write_label_stats(
    source: EpisodeSource, out_dir: Path, *, include_episodes: bool = True
) -> None:
    """Write label_stats.csv (and label_stats_episodes.csv) with the summary.

    Memory: one episode plus one head column at a time; spool files of
    4 bytes per finite train label sit in a temporary folder under ``out_dir``.
    """
    with TemporaryDirectory(prefix=".label_stats-", dir=out_dir) as scratch:
        rows, audit_counts = stream_tables(
            source, out_dir, Path(scratch), include_episodes=include_episodes
        )
    write_csv(out_dir / "label_stats.csv", rows)
    write_summary(
        out_dir,
        "label_stats",
        source.summary(),
        **audit_counts,
        period_error_tolerance_s=PERIOD_TOLERANCE_S,
        mass_offset_tolerance_kg=MASS_TOLERANCE_KG,
        payload_definition="Signed world payload_kg copied to each tick",
        mass_definition="MuJoCo total model mass includes massive terrain geoms",
    )

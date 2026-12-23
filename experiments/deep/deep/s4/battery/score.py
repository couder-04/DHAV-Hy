"""The D77 score of one policy: gate first, then speed subject to floors on every other goal."""

from collections import defaultdict

import numpy as np

from deep.s4.battery.config import BAND_LABELS, ScoreRules

D77_SPEED_KIND = "high"
D77_TRACKING_KINDS = ("band", "high")


def gate_failures(records: list[dict], line_reports: list[dict], rules: ScoreRules) -> list[str]:
    """Return one reason per run that breaks the gate (D77: one event fails).

    A run fails on a fall (tilt beyond the limit or a harness fall event)
    or a leg hit; on self contact only if ``rules.is_self_contact_gated``.
    S3 line cells count only if ``rules.are_lines_gated``.
    """
    reasons = []
    for record in records:
        causes = []
        if record["fell"] or record["harness_fall_events"]:
            causes.append("fall")
        if record["leg_hit_events"]:
            causes.append("leg_hit")
        if rules.is_self_contact_gated and record["self_contact_ticks"]:
            causes.append("self_contact")
        if causes:
            reasons.append(f"{record['scenario']} seed {record['seed']}: {'+'.join(causes)}")
    if rules.are_lines_gated:
        for report in line_reports:
            states = {**report["coarse"], **report["confirmation"]}
            if "fail" in states.values():
                reasons.append(f"line {report['kind']} {report['line_label']}: fail")
    return reasons


def band_tracking_errors(records: list[dict]) -> dict[str, float | None]:
    """Return the pooled vx RMS error (m/s) per D77 band over the band and high runs."""
    squared = defaultdict(list)
    for record in records:
        if record["kind"] in D77_TRACKING_KINDS and record["vx_error_rms_m_s"] is not None:
            squared[record["band"]].append(record["vx_error_rms_m_s"] ** 2)
    return {
        band: float(np.sqrt(np.mean(squared[band]))) if squared[band] else None
        for band in BAND_LABELS
    }


def speed_by_command(records: list[dict]) -> dict[float, dict[str, list[float]]]:
    """Group the high-command runs: command (m/s) -> peak and mean vx lists over episodes."""
    groups: dict[float, dict[str, list[float]]] = {}
    for record in records:
        if record["kind"] != D77_SPEED_KIND or record["peak_vx_m_s"] is None:
            continue
        group = groups.setdefault(record["command_m_s"], {"peak": [], "mean": []})
        group["peak"].append(record["peak_vx_m_s"])
        group["mean"].append(record["mean_vx_m_s"])
    return groups


def speed_terms(groups: dict[float, dict[str, list[float]]]) -> tuple[float | None, float | None]:
    """Return D77's (top speed, mean speed) in m/s over the high commands.

    Top speed is the largest per-command mean of the peak vx; mean speed
    is the mean over commands of the per-command mean vx.
    """
    if not groups:
        return None, None
    top_m_s = max(float(np.mean(group["peak"])) for group in groups.values())
    mean_m_s = float(np.mean([np.mean(group["mean"]) for group in groups.values()]))
    return top_m_s, mean_m_s


def speed_score(top_m_s: float | None, mean_m_s: float | None, rules: ScoreRules) -> float | None:
    """Combine D77's two speed terms with the configured weights."""
    if top_m_s is None or mean_m_s is None:
        return None
    return rules.top_speed_weight * top_m_s + rules.mean_speed_weight * mean_m_s


def floor_failures(records: list[dict], band_errors: dict, rules: ScoreRules) -> list[str]:
    """Return one reason per floor that is broken or cannot be checked."""
    reasons = []
    for band, limit_m_s in rules.band_vx_error_max_m_s.items():
        error_m_s = band_errors.get(band)
        if error_m_s is None:
            reasons.append(f"band {band}: no runs")
        elif error_m_s > limit_m_s:
            reasons.append(f"band {band}: vx error {error_m_s:.3f} > {limit_m_s} m/s")
    d77_records = [record for record in records if record["kind"] in D77_TRACKING_KINDS]
    for name, limit in rules.metric_max.items():
        values = [record.get(name) for record in d77_records]
        if not values or any(value is None for value in values):
            reasons.append(f"{name}: missing in a D77 run")
        elif max(values) > limit:
            reasons.append(f"{name}: {max(values):.4g} > {limit}")
    return reasons


def d77_result(records: list[dict], line_reports: list[dict], rules: ScoreRules) -> dict:
    """Return the D77 verdict: gate, floors, speed terms and the score (None unless eligible)."""
    gate = gate_failures(records, line_reports, rules)
    band_errors = band_tracking_errors(records)
    floors = floor_failures(records, band_errors, rules)
    top_m_s, mean_m_s = speed_terms(speed_by_command(records))
    score = speed_score(top_m_s, mean_m_s, rules)
    is_eligible = not gate and not floors and score is not None
    return {
        "gate_pass": not gate,
        "gate_failures": gate,
        "floors_pass": not floors,
        "floor_failures": floors,
        "band_vx_error_rms_m_s": band_errors,
        "top_speed_m_s": top_m_s,
        "mean_speed_m_s": mean_m_s,
        "speed_score": score,
        "score": score if is_eligible else None,
    }

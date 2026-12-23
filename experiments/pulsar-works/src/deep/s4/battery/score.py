"""The D77 score of one policy: gate first, then speed subject to floors on every other goal."""

from collections import defaultdict

import numpy as np

from deep.s4.battery.config import BAND_LABELS, WHEEL_CAP_SET, ScoreRules

D77_SPEED_KIND = "high"
D77_TRACKING_KINDS = ("band", "high")


def _wheel_gate_limit_rad_s(record: dict, rules: ScoreRules) -> float | None:
    scenario_cap = record.get("wheel_speed_cap_rad_s")
    if rules.is_wheel_speed_gated and scenario_cap is not None:
        return float(scenario_cap)
    if rules.wheel_speed_gate_rad_s is not None:
        # Never fail a higher-cap reference run (e.g. 45 rad/s) against a 33-35 global gate.
        if scenario_cap is not None and float(scenario_cap) > rules.wheel_speed_gate_rad_s:
            return None
        return float(rules.wheel_speed_gate_rad_s)
    return None


def _wheel_gate_peak_rad_s(record: dict, rules: ScoreRules) -> float | None:
    key = (
        "peak_motor_driven_wheel_speed_rad_s"
        if rules.wheel_speed_gate_metric == "motor_driven"
        else "peak_wheel_speed_rad_s"
    )
    return record.get(key)


def _is_d77_record(record: dict) -> bool:
    return record.get("scenario_set", "d77") == "d77"


def gate_failures(records: list[dict], line_reports: list[dict], rules: ScoreRules) -> list[str]:
    """Return one reason per run that breaks the gate (D77: one event fails).

    A run fails on a fall (tilt beyond limit, harness fall, or organiser fall
    when enabled), a leg hit, self contact (when ``is_self_contact_gated``), or
    wheel speed exceeding the configured gate limit + tolerance.
    """
    reasons = []
    for record in records:
        causes = []
        is_org_fall = bool(record.get("organiser_fell")) and (
            rules.is_organiser_fall_gated or record.get("scenario_set") == WHEEL_CAP_SET
        )
        if record["fell"] or record["harness_fall_events"] or is_org_fall:
            causes.append("fall")
        if record["leg_hit_events"] or record.get("leg_hit_ticks", 0):
            causes.append("leg_hit")
        if rules.is_self_contact_gated and record["self_contact_ticks"]:
            causes.append("self_contact")
        gate_rad_s = _wheel_gate_limit_rad_s(record, rules)
        if gate_rad_s is not None:
            peak_rad_s = _wheel_gate_peak_rad_s(record, rules)
            limit_rad_s = gate_rad_s + rules.wheel_speed_gate_tolerance_rad_s
            if peak_rad_s is None or not np.isfinite(peak_rad_s) or peak_rad_s > limit_rad_s:
                causes.append("wheel_speed")
        if causes:
            reasons.append(f"{record['scenario']} seed {record['seed']}: {'+'.join(causes)}")
    if rules.are_lines_gated:
        if not line_reports:
            reasons.append("gated lines: no reports")
        for report in line_reports:
            states = {**report["coarse"], **report["confirmation"]}
            if "fail" in states.values():
                reasons.append(f"line {report['kind']} {report['line_label']}: fail")
    return reasons


def band_tracking_errors(records: list[dict]) -> dict[str, float | None]:
    """Return the pooled vx RMS error (m/s) per D77 band over D77 band and high runs."""
    squared = defaultdict(list)
    for record in records:
        if (
            _is_d77_record(record)
            and record["kind"] in D77_TRACKING_KINDS
            and record["vx_error_rms_m_s"] is not None
        ):
            squared[record["band"]].append(record["vx_error_rms_m_s"] ** 2)
    return {
        band: float(np.sqrt(np.mean(squared[band]))) if squared[band] else None
        for band in BAND_LABELS
    }


def speed_by_command(records: list[dict]) -> dict[float, dict[str, list[float]]]:
    """Group the D77 high-command runs: command (m/s) -> peak and mean vx lists over episodes."""
    groups: dict[float, dict[str, list[float]]] = {}
    for record in records:
        if (
            not _is_d77_record(record)
            or record["kind"] != D77_SPEED_KIND
            or record["peak_vx_m_s"] is None
        ):
            continue
        group = groups.setdefault(record["command_m_s"], {"peak": [], "mean": []})
        group["peak"].append(record["peak_vx_m_s"])
        group["mean"].append(record["mean_vx_m_s"])
    return groups


def speed_terms(groups: dict[float, dict[str, list[float]]]) -> tuple[float | None, float | None]:
    """Return D77's (top speed, mean speed) in m/s over the high commands."""
    if not groups:
        return None, None
    top_m_s = max(float(np.mean(group["peak"])) for group in groups.values())
    mean_m_s = float(np.mean([np.mean(group["mean"]) for group in groups.values()]))
    return top_m_s, mean_m_s


def speed_score(top_m_s: float | None, mean_m_s: float | None, rules: ScoreRules) -> float | None:
    """Return the score the win rule compares: the mean speed (D109 Q29) or the weighted sum."""
    if top_m_s is None or mean_m_s is None:
        return None
    if rules.score_order == "mean_speed_then_top_speed":
        return mean_m_s
    assert rules.top_speed_weight is not None and rules.mean_speed_weight is not None
    return rules.top_speed_weight * top_m_s + rules.mean_speed_weight * mean_m_s


def floor_failures(records: list[dict], band_errors: dict, rules: ScoreRules) -> list[str]:
    """Return one reason per floor that is broken or cannot be checked."""
    reasons = []
    for band, limit_m_s in rules.band_vx_error_max_m_s.items():
        error_m_s = band_errors.get(band)
        if error_m_s is None:
            reasons.append(f"band {band}: no runs")
        elif not np.isfinite(error_m_s):
            reasons.append(f"band {band}: non-finite vx error")
        elif error_m_s > limit_m_s:
            reasons.append(f"band {band}: vx error {error_m_s:.3f} > {limit_m_s} m/s")
    d77_records = [
        record
        for record in records
        if _is_d77_record(record) and record["kind"] in D77_TRACKING_KINDS
    ]
    for name, limit in rules.metric_max.items():
        values = [record[name] for record in d77_records if record.get(name) is not None]
        if (
            not values
            or len(values) != len(d77_records)
            or any(not np.isfinite(value) for value in values)
        ):
            reasons.append(f"{name}: missing or non-finite in a D77 run")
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
        "score_order": rules.score_order,
    }

"""Per-checkpoint aggregates and paired speed-loss summaries for the wheel_cap battery set."""

from collections import defaultdict

import numpy as np

from deep.s4.battery.config import (
    BAND_LABELS,
    HIGH_COMMAND_START_M_S,
    WHEEL_CAP_SET,
    ScoreRules,
)
from deep.s4.battery.score import gate_failures

WHEEL_CAP_SPEED_KINDS = ("cap_band", "cap_dash")


def _is_clean_run(record: dict) -> bool:
    return (
        not record.get("fell")
        and not record.get("harness_fall_events")
        and not record.get("organiser_fell")
    )


def _mean_or_none(values: list[float | None]) -> float | None:
    valid = [float(value) for value in values if value is not None and np.isfinite(value)]
    return float(np.mean(valid)) if valid else None


def _max_or_none(values: list[float | None]) -> float | None:
    valid = [float(value) for value in values if value is not None and np.isfinite(value)]
    return float(max(valid)) if valid else None


def _cap_band_errors(cap_records: list[dict]) -> dict[str, float | None]:
    squared = defaultdict(list)
    for record in cap_records:
        if record["kind"] in WHEEL_CAP_SPEED_KINDS and record.get("vx_error_rms_m_s") is not None:
            squared[record["band"]].append(record["vx_error_rms_m_s"] ** 2)
    return {
        band: float(np.sqrt(np.mean(squared[band]))) if squared[band] else None
        for band in BAND_LABELS
    }


def _summarize_single_cap(cap_records: list[dict], rules: ScoreRules) -> dict:
    cap_gate = gate_failures(cap_records, [], rules)
    clean_high = [
        record
        for record in cap_records
        if _is_clean_run(record)
        and record["kind"] in WHEEL_CAP_SPEED_KINDS
        and record["command_m_s"] >= HIGH_COMMAND_START_M_S
        and record.get("mean_vx_m_s") is not None
    ]
    by_cmd: dict[float, list[dict]] = defaultdict(list)
    for record in clean_high:
        by_cmd[record["command_m_s"]].append(record)
    mean_speed_high = (
        float(np.mean([np.mean([r["mean_vx_m_s"] for r in group]) for group in by_cmd.values()]))
        if by_cmd
        else None
    )
    top_speed = (
        max(float(np.mean([r["peak_vx_m_s"] for r in group])) for group in by_cmd.values())
        if by_cmd
        else None
    )
    sustained_vals = [
        float(
            np.mean(
                [
                    r["sustained_peak_vx_m_s"]
                    for r in group
                    if r.get("sustained_peak_vx_m_s") is not None
                ]
            )
        )
        for group in by_cmd.values()
        if any(r.get("sustained_peak_vx_m_s") is not None for r in group)
    ]
    clean_dash = [
        record for record in cap_records if _is_clean_run(record) and record["kind"] == "cap_dash"
    ]
    measured_100m = [r["time_to_100m_s"] for r in clean_dash if r.get("time_to_100m_s") is not None]
    return {
        "gate_pass": not cap_gate,
        "peak_wheel_speed_rad_s": _max_or_none(
            [record.get("peak_wheel_speed_rad_s") for record in cap_records]
        ),
        "peak_motor_driven_wheel_speed_rad_s": _max_or_none(
            [record.get("peak_motor_driven_wheel_speed_rad_s") for record in cap_records]
        ),
        "mean_speed_high_m_s": mean_speed_high,
        "top_speed_m_s": top_speed,
        "sustained_top_speed_m_s": max(sustained_vals) if sustained_vals else None,
        "best_100m_time_s": float(min(measured_100m)) if measured_100m else None,
        "projected_100m_time_s": _mean_or_none(
            [record.get("projected_100m_time_s") for record in clean_dash]
        ),
        "band_vx_error_rms_m_s": _cap_band_errors(cap_records),
        "mean_skate_share_high": _mean_or_none([r.get("leg_skate_share") for r in clean_high]),
        "mean_at_cap_fraction_high": _mean_or_none(
            [r.get("wheel_at_cap_fraction") for r in clean_high]
        ),
        "falls": sum(not _is_clean_run(record) for record in cap_records),
        "leg_hit_rows": sum(
            bool(record.get("leg_hit_events") or record.get("leg_hit_ticks"))
            for record in cap_records
        ),
        "self_contact_rows": sum(bool(record.get("self_contact_ticks")) for record in cap_records),
    }


def wheel_cap_speed_loss(
    cap_records: list[dict], reference_cap_rad_s: float = 45.0
) -> dict[str, dict]:
    """Compute paired speed and 100 m time differences vs ``reference_cap_rad_s``."""
    by_cap_key: dict[float, dict[tuple[str, float, int], dict]] = defaultdict(dict)
    for record in cap_records:
        cap = record.get("wheel_speed_cap_rad_s")
        seed_index = record.get("seed_index")
        if (
            cap is None
            or seed_index is None
            or not _is_clean_run(record)
            or record["kind"] not in WHEEL_CAP_SPEED_KINDS
        ):
            continue
        by_cap_key[float(cap)][
            (record["kind"], float(record["command_m_s"]), int(seed_index))
        ] = record
    ref_map = by_cap_key.get(float(reference_cap_rad_s), {})
    if not ref_map:
        return {}
    losses: dict[str, dict] = {}
    for cap in sorted(by_cap_key):
        if abs(cap - reference_cap_rad_s) < 1e-9:
            continue
        cap_map = by_cap_key[cap]
        shared = sorted(set(cap_map) & set(ref_map))
        if not shared:
            continue
        seed_deltas: dict[int, list[float]] = defaultdict(list)
        mean_deltas, ref_means, dash_deltas = [], [], []
        for key in shared:
            kind, _, seed_index = key
            cap_rec, ref_rec = cap_map[key], ref_map[key]
            if cap_rec.get("mean_vx_m_s") is not None and ref_rec.get("mean_vx_m_s") is not None:
                delta = float(cap_rec["mean_vx_m_s"] - ref_rec["mean_vx_m_s"])
                mean_deltas.append(delta)
                ref_means.append(float(ref_rec["mean_vx_m_s"]))
                seed_deltas[seed_index].append(delta)
            if kind == "cap_dash":
                cap_t = cap_rec.get("time_to_100m_s") or cap_rec.get("projected_100m_time_s")
                ref_t = ref_rec.get("time_to_100m_s") or ref_rec.get("projected_100m_time_s")
                if cap_t is not None and ref_t is not None:
                    dash_deltas.append(float(cap_t - ref_t))
        max_cmd = max(cmd for _, cmd, _ in shared)
        top_deltas = [
            float(cap_map[k]["peak_vx_m_s"] - ref_map[k]["peak_vx_m_s"])
            for k in shared
            if k[1] == max_cmd
            and cap_map[k].get("peak_vx_m_s") is not None
            and ref_map[k].get("peak_vx_m_s") is not None
        ]
        per_seed = [float(np.mean(vals)) for vals in seed_deltas.values()]
        delta_mean = float(np.mean(mean_deltas)) if mean_deltas else None
        ref_mean = float(np.mean(ref_means)) if ref_means else 0.0
        losses[f"{cap:g}"] = {
            "delta_mean_speed_m_s": delta_mean,
            "delta_mean_speed_pct": (
                100.0 * delta_mean / ref_mean if delta_mean is not None and ref_mean > 0.0 else None
            ),
            "delta_top_speed_m_s": float(np.mean(top_deltas)) if top_deltas else None,
            "delta_100m_time_s": float(np.mean(dash_deltas)) if dash_deltas else None,
            "delta_mean_speed_se_m_s": (
                float(np.std(per_seed, ddof=1) / np.sqrt(len(per_seed)))
                if len(per_seed) >= 2
                else None
            ),
        }
    return losses


def wheel_cap_result(
    records: list[dict], rules: ScoreRules, *, reference_cap_rad_s: float = 45.0
) -> dict:
    """Return per-cap summary, paired speed loss vs reference cap and gate verdict."""
    cap_records = [record for record in records if record.get("scenario_set") == WHEEL_CAP_SET]
    gate = gate_failures(cap_records, [], rules)
    grouped: dict[float, list[dict]] = defaultdict(list)
    for record in cap_records:
        cap = record.get("wheel_speed_cap_rad_s")
        if cap is not None:
            grouped[float(cap)].append(record)
    return {
        "gate_pass": not gate,
        "gate_failures": gate,
        "by_cap": {
            f"{cap:g}": _summarize_single_cap(grouped[cap], rules) for cap in sorted(grouped)
        },
        "loss_vs_45": wheel_cap_speed_loss(cap_records, reference_cap_rad_s),
    }

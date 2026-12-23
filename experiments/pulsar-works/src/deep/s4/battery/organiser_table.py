"""Summary of the organisers' 30 Nov scenario set, in the layout of their feedback.

Their summary row is "falls · self-contact rows · near misses < 0.03 m · max vx"
(max vx = the peak speed of the fastest clean run). The detail rows carry the
per-run values they quote: fall time and tilt, self-contact ticks, peak force
and pairs, minimum clearance and pair, leg hits, delivered and slide-back speed.
"""

from deep.s4.battery.scenarios import ORGANISER_SET

DETAIL_COLUMNS = (
    "scenario",
    "seed",
    "command_m_s",
    "slope_deg",
    "payload_kg",
    "fell",
    "upright_fraction",
    "height_mean_m",
    "fall_time_s",
    "max_tilt_deg",
    "self_contact_ticks",
    "self_contact_max_force_n",
    "self_contact_pairs",
    "min_self_clearance_m",
    "min_self_clearance_pair",
    "is_near_miss",
    "leg_hit_events",
    "peak_vx_m_s",
    "peak_wheel_speed_rad_s",
    "mean_vx_m_s",
    "slide_back_mean_m_s",
    "slide_back_peak_m_s",
)


def organiser_records(records: list[dict]) -> list[dict]:
    """Return the runs of the ``organiser_2026_11_30`` set."""
    return [record for record in records if record["scenario_set"] == ORGANISER_SET]


def _fell(record: dict, count_harness_falls: bool) -> bool:
    # D109 Q28: the evaluator's own rule when it was measured, else the tilt-limit fall.
    fell = record["organiser_fell"] if "organiser_fell" in record else record["fell"]
    return bool(fell or (count_harness_falls and record.get("harness_fall_events")))


def organiser_summary(records: list[dict], *, count_harness_falls: bool = True) -> dict:
    """Count falls, self-contact rows, near misses and the fastest clean run's peak vx."""
    runs = organiser_records(records)
    clean = [
        record
        for record in runs
        if not _fell(record, count_harness_falls)
        and not record["self_contact_ticks"]
        and not record["leg_hit_events"]
        and record["peak_vx_m_s"] is not None
    ]
    fastest = max(clean, key=lambda record: record["peak_vx_m_s"], default=None)
    return {
        "runs": len(runs),
        "falls": sum(_fell(record, count_harness_falls) for record in runs),
        "self_contact_rows": sum(bool(record["self_contact_ticks"]) for record in runs),
        "near_misses": sum(bool(record["is_near_miss"]) for record in runs),
        "leg_hit_rows": sum(bool(record["leg_hit_events"]) for record in runs),
        "max_vx_m_s": fastest["peak_vx_m_s"] if fastest else None,
        "max_vx_scenario": fastest["scenario"] if fastest else None,
    }


def organiser_detail_rows(records: list[dict], *, count_harness_falls: bool = True) -> list[dict]:
    """Return one flat row per organiser run (lists joined with ';')."""
    rows = []
    for record in organiser_records(records):
        row = {column: record.get(column) for column in DETAIL_COLUMNS}
        row["fell"] = _fell(record, count_harness_falls)
        row["self_contact_pairs"] = ";".join(record["self_contact_pairs"])
        rows.append(row)
    return rows


def organiser_text(policy: str, summary: dict) -> str:
    """Return the one-line summary in the organisers' words."""
    max_vx = "n/a" if summary["max_vx_m_s"] is None else f"{summary['max_vx_m_s']:.2f} m/s"
    return (
        f"{policy}: {summary['falls']} falls · {summary['self_contact_rows']} self-contact rows · "
        f"{summary['near_misses']} near misses · {summary['leg_hit_rows']} leg-hit rows · "
        f"max vx {max_vx} ({summary['runs']} runs)"
    )

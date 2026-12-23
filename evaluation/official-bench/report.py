"""Scorecard generation: writes results.json, summary.csv, and REPORT.md."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def write_outputs(
    results: list[dict[str, Any]],
    out_dir: Path,
    *,
    policy_path: str,
    deploy_path: str,
    vmax: float,
) -> None:
    """Persist raw JSON, flat CSV summary, and markdown failure report."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    csv_fields = [
        "tag",
        "category",
        "severity",
        "terrain",
        "passed",
        "safety_passed",
        "fell",
        "fell_at_s",
        "self_contact_steps",
        "min_clearance_m",
        "knee_min_m",
        "hip_abs_max",
        "hip_abs_max_rolling",
        "roll_maxabs_deg",
        "pitch_maxabs_deg",
        "peak_1s_m_s",
        "speed_mean_m_s",
        "vx_ratio",
        "yaw_ratio",
        "track_lin_exp",
        "track_yaw_exp",
        "cot",
        "grf_foot_peak_bw",
        "fail_reasons",
    ]
    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields)
        writer.writeheader()
        for row in results:
            flat = {k: row.get(k) for k in csv_fields}
            flat["fail_reasons"] = "; ".join(row.get("fail_reasons") or [])
            writer.writerow(flat)

    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in results:
        by_cat[row["category"]].append(row)

    total = len(results)
    safety_ok = sum(bool(r.get("safety_passed", r["passed"])) for r in results)
    passed = sum(bool(r["passed"]) for r in results)
    falls = sum(bool(r["fell"]) for r in results)
    self_hits = sum(r["self_contact_steps"] > 0 for r in results)

    lines = [
        "# Official Organiser-Rule Benchmark Report",
        "",
        f"- **Policy:** `{policy_path}`",
        f"- **Deploy contract:** `{deploy_path}`",
        f"- **Max forward command (`vmax`):** `{vmax} m/s`",
        f"- **Overall:** **{passed} / {total} full gate passed** | **Hard safety:** **{safety_ok} / {total}** | **Falls:** `{falls}` | **Self-contact runs:** `{self_hits}`",
        "",
        "## Category Breakdown",
        "",
        "| Category | Full Pass | Hard Safety | Falls | Self-Contact | Min Knee (m) | Max Roll (deg) | Max Pitch (deg) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cat, rows in sorted(by_cat.items()):
        c_pass = sum(bool(r["passed"]) for r in rows)
        c_safe = sum(bool(r.get("safety_passed", r["passed"])) for r in rows)
        c_fall = sum(bool(r["fell"]) for r in rows)
        c_self = sum(r["self_contact_steps"] > 0 for r in rows)
        min_knee = min(r["knee_min_m"] for r in rows)
        max_roll = max(r["roll_maxabs_deg"] for r in rows)
        max_pitch = max(r["pitch_maxabs_deg"] for r in rows)
        lines.append(
            f"| `{cat}` | {c_pass}/{len(rows)} | {c_safe}/{len(rows)} | {c_fall} | {c_self} | {min_knee:.3f} | {max_roll:.1f} | {max_pitch:.1f} |"
        )

    failures = [r for r in results if not r["passed"]]
    lines.extend(["", f"## Failed Cases ({len(failures)})", ""])
    if not failures:
        lines.append("All benchmark scenarios passed.")
    else:
        lines.append("| Scenario | Severity | Reasons | Peak Speed | Knee Min | Roll Max | Pitch Max |")
        lines.append("|---|---|---|---:|---:|---:|---:|")
        for r in failures:
            reasons = ", ".join(r["fail_reasons"])
            lines.append(
                f"| `{r['tag']}` | {r['severity']} | {reasons} | "
                f"{r['peak_1s_m_s']:.2f} m/s | {r['knee_min_m']:.3f} m | "
                f"{r['roll_maxabs_deg']:.1f}° | {r['pitch_maxabs_deg']:.1f}° |"
            )

    (out_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


#!/usr/bin/env python3
"""Aggregate T22 frontier scan JSONL outputs into frontier.csv and summary stats."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCAN_FILES = [ROOT / f"scan_{tag}.jsonl" for tag in ("f1", "f2", "f3", "f4", "f5", "f6")]
OUT_CSV = ROOT / "frontier.csv"

rows = []
for p in SCAN_FILES:
    if not p.exists():
        continue
    tag = p.stem.replace("scan_", "")
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        mz = min(r["min_z"] for r in d["dashes"])
        ym = max(r["y_max"] for r in d["dashes"])
        rm = max(r["rim_peak"] for r in d["dashes"])
        t100_mean = None
        ts = [r["t_100"] for r in d["dashes"] if r.get("t_100") is not None]
        if ts:
            t100_mean = round(sum(ts) / len(ts), 3)
        rows.append({
            "scan": tag,
            "name": d["name"],
            "falls": f"{d['falls']}/{d['n_runs']}",
            "exits": d["exits"],
            "t100_min": d["t100_min"],
            "t100_max": d["t100_max"],
            "t100_mean": t100_mean,
            "vx_peak_max": d["vx_peak_max"],
            "vx_peak_mean": d["vx_peak_mean"],
            "vx_sust_mean": d["vx_sust_mean"],
            "rim_peak": rm,
            "pitch_max": d["pitch_max"],
            "roll_max": d["roll_max"],
            "min_z": mz,
            "y_max": ym,
            "self_col_max": d["self_col_max"],
            "nw_floor_max": d["nw_floor_max"],
            "stop_mean": d["stop_mean"],
            "overrides": json.dumps(d["overrides"], sort_keys=True),
        })

with open(OUT_CSV, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

print(f"Wrote {len(rows)} rows to {OUT_CSV}")
clean = [r for r in rows if r["falls"].startswith("0/") and r["exits"] == 0 and r["self_col_max"] == 0 and r["nw_floor_max"] == 0 and r["t100_mean"] is not None]
print("Top 10 clean by t100_mean:")
for r in sorted(clean, key=lambda x: x["t100_mean"])[:10]:
    print(f"  {r['name']:18s} t={r['t100_min']}-{r['t100_max']} pk={r['vx_peak_max']:.3f} sust={r['vx_sust_mean']:.3f} mz={r['min_z']:.3f} ym={r['y_max']:.3f} pit={r['pitch_max']:.2f} rol={r['roll_max']:.2f}")
print("Top 10 clean by vx_peak_max:")
for r in sorted(clean, key=lambda x: -x["vx_peak_max"])[:10]:
    print(f"  {r['name']:18s} pk={r['vx_peak_max']:.3f} sust={r['vx_sust_mean']:.3f} t={r['t100_min']}-{r['t100_max']} pit={r['pitch_max']:.2f} rol={r['roll_max']:.2f}")
print("Boundary / failure / scuff rows:")
for r in rows:
    if not r["falls"].startswith("0/") or r["nw_floor_max"] > 0 or r["self_col_max"] > 0 or r["exits"] > 0 or r["pitch_max"] > 14.0 or r["roll_max"] > 12.0 or (r["t100_mean"] and r["t100_mean"] > 17.5):
        print(f"  {r['name']:18s} f={r['falls']} t={r['t100_min']}-{r['t100_max']} pk={r['vx_peak_max']} sust={r['vx_sust_mean']} pit={r['pitch_max']} rol={r['roll_max']} ym={r['y_max']} sc={r['self_col_max']} nw={r['nw_floor_max']}")

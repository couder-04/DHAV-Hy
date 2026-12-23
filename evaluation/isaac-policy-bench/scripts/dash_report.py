#!/usr/bin/env python3
"""Speed report of 100 m dash runs from their step logs.   python scripts/dash_report.py results/dash_*   (folders written by run_policy.py / vast/record_dash.sh)

Per run: outcome, command, peak speed, mean speed while the command is active, SUSTAINED speed (the highest speed held without dropping below it for 2 s),
tracking error (rmse and mean of vx - command over the active command window), distance and fall time. vx is the body-frame forward velocity."""
import json
import sys
from pathlib import Path

import numpy as np


def sustained(v, dt, hold_s=2.0):
    n = max(int(round(hold_s / dt)), 1)
    if len(v) < n:
        return float(np.min(v)) if len(v) else 0.0
    w = np.lib.stride_tricks.sliding_window_view(v, n).min(axis=1)
    return float(w.max())


def report(run_dir: Path) -> dict:
    m = [json.loads(l) for l in open(run_dir / "metrics.jsonl") if l.strip()]
    out = []
    for r in m:
        logs = sorted((run_dir / "steplogs").glob("*.npz"))
        logs = [p for p in logs if not p.name.endswith("__probe.npz")]
        row = {"run": run_dir.name, "profile": r["profile"], "seed": r["seed"], "fell": bool(r["fell"]), "finished": bool(r.get("finished_course")),
               "fall_time_s": r.get("fall_time_s"), "distance_m": r.get("distance_m"), "dash_time_s": r.get("dash_time_s")}
        if logs:
            d = np.load(logs[0])
            t, cmd, vx = d["t"], d["cmd"][:, 0], d["v_body"][:, 0]
            n_ev = len(t) if not r["fell"] else int(np.searchsorted(t, r["fall_time_s"]) + 1)
            if "post_start_idx" in d.files:
                n_ev = min(n_ev, int(d["post_start_idx"]))
            t, cmd, vx = t[:n_ev], cmd[:n_ev], vx[:n_ev]
            act = cmd > 0.05
            dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.02
            row.update({"command_mps": float(cmd.max()) if len(cmd) else 0.0, "peak_mps": float(vx.max()),
                        "mean_mps_while_commanded": float(vx[act].mean()) if act.any() else 0.0,
                        "sustained_2s_mps": sustained(vx[act], dt) if act.any() else 0.0,
                        "rmse_vx_mps": float(np.sqrt(np.mean((vx[act] - cmd[act]) ** 2))) if act.any() else 0.0,
                        "mean_error_vx_mps": float(np.mean(vx[act] - cmd[act])) if act.any() else 0.0})
        out.append(row)
    return out


if __name__ == "__main__":
    rows = [x for p in sys.argv[1:] for x in report(Path(p))]
    cols = ["run", "profile", "seed", "fell", "finished", "fall_time_s", "distance_m", "command_mps", "peak_mps", "mean_mps_while_commanded", "sustained_2s_mps",
            "rmse_vx_mps", "mean_error_vx_mps", "dash_time_s"]
    print("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join("-" if r.get(c) is None else (f"{r[c]:.2f}" if isinstance(r[c], float) else str(r[c])) for c in cols) + " |")

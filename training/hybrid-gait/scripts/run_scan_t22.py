#!/usr/bin/env python3
"""Single-process frontier scanner for T22_speed-limit.

Exports each variant into work/runs/T22_speed-limit/<name>/ and runs driven 100 m
dashes (no reset) logging speed, pitch/roll, self-collision, and floor contacts.

Usage (from work/ with `source local.env`):
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=teacher_src:. $PY runs/T22_speed-limit/run_scan_t22.py <tag> <spec_json>
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

WORK = Path(__file__).resolve().parents[2]
RUN_DIR = Path(__file__).resolve().parent

_et_spec = importlib.util.spec_from_file_location("export_t22", RUN_DIR / "export_t22.py")
et = importlib.util.module_from_spec(_et_spec)
_et_spec.loader.exec_module(et)

_pt_spec = importlib.util.spec_from_file_location("probe_t22", RUN_DIR / "probe_t22.py")
pt = importlib.util.module_from_spec(_pt_spec)
_pt_spec.loader.exec_module(pt)

import copykit.orgsim as O


def eval_variant(name: str, overrides: dict, use_f3v8: bool = True, cmd: float = 7.0, n: int = 1) -> dict:
    t0 = time.time()
    out_dir = RUN_DIR / name
    ckpt = WORK / "runs/t18/ck/t18_B3s2/model_499.pt"
    et.export_variant(ckpt, out_dir, overrides, use_f3v8_base=use_f3v8)
    rt = O.load_policy(str(out_dir / "final.pt"))

    dashes = []
    for s in range(n):
        for drv in ("suite", "human"):
            dashes.append(pt.dash_trace(rt, cmd=cmd, driver=drv, seed=s, payload=False))

    t100s = [d["t_100"] for d in dashes if d["t_100"] is not None]
    peaks = [d["vx_peak"] for d in dashes]
    susts = [d["vx_sust"] for d in dashes if d["vx_sust"] is not None]
    falls = sum(d["fell"] for d in dashes)
    exits = sum(d["lane_exit"] for d in dashes)
    pitch_max = max(d["peak_pitch_deg"] for d in dashes)
    roll_max = max(d["peak_roll_deg"] for d in dashes)
    sc_max = max(d["self_col"] for d in dashes)
    nw_max = max(d["nw_floor"] for d in dashes)
    stops = [d["stop_dist"] for d in dashes if d["stop_dist"] is not None]

    return {
        "name": name,
        "use_f3v8": use_f3v8,
        "overrides": overrides,
        "falls": falls,
        "n_runs": len(dashes),
        "exits": exits,
        "t100_min": min(t100s) if t100s else None,
        "t100_max": max(t100s) if t100s else None,
        "vx_peak_max": max(peaks) if peaks else None,
        "vx_peak_mean": round(float(np.mean(peaks)), 3) if peaks else None,
        "vx_sust_mean": round(float(np.mean(susts)), 3) if susts else None,
        "pitch_max": pitch_max,
        "roll_max": roll_max,
        "self_col_max": sc_max,
        "nw_floor_max": nw_max,
        "stop_mean": round(float(np.mean(stops)), 3) if stops else None,
        "dashes": dashes,
        "elapsed_s": round(time.time() - t0, 1),
    }


def main() -> None:
    tag = sys.argv[1]
    specs = json.loads(Path(sys.argv[2]).read_text())
    log_path = RUN_DIR / f"scan_{tag}.jsonl"
    for item in specs:
        rec = eval_variant(
            item["name"],
            item.get("overrides", {}),
            use_f3v8=bool(item.get("f3v8", True)),
            cmd=float(item.get("cmd", 7.0)),
            n=int(item.get("n", 1)),
        )
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(
            f"{rec['name']:24s} | f={rec['falls']}/{rec['n_runs']} ex={rec['exits']} sc={rec['self_col_max']} nw={rec['nw_floor_max']} | "
            f"t100={rec['t100_min']}..{rec['t100_max']} | pk={rec['vx_peak_max']} (mn={rec['vx_peak_mean']}) | "
            f"sust={rec['vx_sust_mean']} | pit={rec['pitch_max']} rol={rec['roll_max']} | stp={rec['stop_mean']}",
            flush=True,
        )


if __name__ == "__main__":
    main()

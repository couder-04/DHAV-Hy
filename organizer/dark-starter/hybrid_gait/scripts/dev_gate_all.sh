#!/bin/bash
W="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$W"; source local.env
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" PYTHONPATH=.
for v in "$@"; do
  $PY runs/t19/dev_gate.py runs/t19/arms/$v/final.pt runs/t19/dev/$v 40 12 > runs/t19/dev_$v.log 2>&1
  python3 - "$v" <<'PY' >> runs/t19/dev_gate.log
import json, sys
v = sys.argv[1]
try:
    d = json.load(open(f"runs/t19/dev/{v}/summary.json")); g, s = d["dash"], d["stand"]
    print(v, "| full stick", d["full_stick_vx"], "| dash falls", g["falls_str"], "| exits", g["lane_exits_str"], "| finished", g["finished"], "| t100 med", round(g["t100_median"], 2), "| stand", s["falls_str"])
except Exception as e: print(v, "FAILED", e)
PY
done; echo "DEV DONE" >> runs/t19/dev_gate.log

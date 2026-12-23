"""Print a compact table of one or more sim2real-bench results (bench.json), one row per factor.

Usage: python summ_bench.py <name>=<bench.json> [<name>=<bench.json> ...]
For each factor and level: success rate on the scenarios the policy passes with no factor
(the bench's "scored" scenarios). "top" is the strongest level with 100 % success.
"""
import json, sys

runs = [a.split("=", 1) for a in sys.argv[1:]]
data = {n: json.load(open(p)) for n, p in runs}
for n, b in data.items():
    s, g = b["sweep"], b["gates"]
    print(f"== {n}: nominal per scenario {s['nominal_scenario_ok']}")
    print(f"   parity f32 vs f64 {b['parity']['max_diff_f32_vs_f64']}, gates "
          + ", ".join(f"{k} {'pass' if (v['pass'] if isinstance(v, dict) else v) else 'FAIL'}" for k, v in g.items()))
factors = list(next(iter(data.values()))["sweep"]["factors"])
print(f"\n{'factor':20} {'levels':28} " + " ".join(f"{n:>26}" for n in data))
for f in factors:
    lv = next(iter(data.values()))["sweep"]["factors"][f]["levels"]
    vals = "/".join(f"{l['value']:g}" for l in lv)
    cells = []
    for n, b in data.items():
        L = b["sweep"]["factors"][f]["levels"]
        rates = [l["success_rate"] for l in L]
        top = max([l["value"] for l in L if l["success_rate"] >= 1.0], default=None)
        cells.append(f"{'/'.join(f'{r:.2f}' for r in rates)} top {top if top is not None else '-'}")
    print(f"{f:20} {vals:28} " + " ".join(f"{c:>26}" for c in cells))

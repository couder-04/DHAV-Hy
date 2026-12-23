#!/usr/bin/env python3
"""Helpers for the Vast.ai shell scripts (pure Python, tested). JSON field names come from `vastai ... --raw`
output; the price field is looked up under several names and the rent script REFUSES to continue if none is found.

    offers.py table  FILE            print the offers table
    offers.py lookup FILE OFFER_ID   print: gpu|dph|disk|inet_down|storage_cost  (exit 1 if not found / no price)
"""
from __future__ import annotations

import json
import sys

PRICE_KEYS = ("dph_total", "dph", "dph_base")


def price(o: dict):
    for k in PRICE_KEYS:
        v = o.get(k)
        if isinstance(v, (int, float)) and v > 0:
            return float(v)
    return None


def table(offers: list[dict]) -> str:
    L = [f"{'id':>9} {'gpu':<14} {'#':>2} {'$/h':>7} {'disk GB':>8} {'down Mb/s':>9} {'up Mb/s':>8} {'reliab':>7} {'driver':>12} {'cuda':>5} {'loc':>4}"]
    for o in offers:
        p = price(o)
        L.append(f"{o.get('id', '?'):>9} {str(o.get('gpu_name', '?')):<14} {o.get('num_gpus', '?'):>2} "
                 f"{('n/a' if p is None else f'{p:.3f}'):>7} {o.get('disk_space', 0):>8.0f} {o.get('inet_down', 0):>9.0f} "
                 f"{o.get('inet_up', 0):>8.0f} {o.get('reliability2', o.get('reliability', 0)):>7.3f} "
                 f"{str(o.get('driver_version', '?')):>12} {o.get('cuda_max_good', o.get('cuda_vers', '?'))!s:>5} {str(o.get('geolocation', '?')):>4}")
    return "\n".join(L)


def lookup(offers: list[dict], offer_id: int):
    for o in offers:
        if int(o.get("id", -1)) == int(offer_id):
            p = price(o)
            if p is None:
                return None
            return {"gpu": o.get("gpu_name", "?"), "dph": p, "disk": o.get("disk_space", 0), "inet_down": o.get("inet_down", 0),
                    "storage_cost": o.get("storage_cost", 0)}
    return None


def main(argv):
    if len(argv) >= 3 and argv[1] == "table":
        print(table(json.load(open(argv[2]))))
        return 0
    if len(argv) == 4 and argv[1] == "lookup":
        r = lookup(json.load(open(argv[2])), int(argv[3]))
        if r is None:
            print("offer not found in the saved search, or it has no price", file=sys.stderr)
            return 1
        print(f"{r['gpu']}|{r['dph']:.4f}|{r['disk']:.0f}|{r['inet_down']:.0f}|{r['storage_cost']}")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))

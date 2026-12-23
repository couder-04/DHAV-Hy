#!/usr/bin/env python
"""Summarise official-script results (runs.csv from the flat battery and the terrain pass) into a table.

  summarize_official.py results/official_eval   -> prints a markdown table for every <name>_flat_runs.csv found
"""
import csv
import sys
from pathlib import Path

ZERO = ("cmd_vy", "cmd_wz", "cmd_h", "cmd_pitch", "cmd_roll")


def straight(x):
    return all(x.get(k, "0.0") in ("0.0", "0") for k in ZERO)


def summary(folder: Path, name: str) -> dict:
    fl = list(csv.DictReader(open(folder / f"{name}_flat_runs.csv")))
    tr = list(csv.DictReader(open(folder / f"{name}_terrain_runs.csv")))
    fz = sorted([x for x in fl if straight(x)], key=lambda x: float(x["cmd_vx"]))
    hi = [x for x in fz if float(x["cmd_vx"]) >= 5]
    un = [x for x in tr if x["terrain"] == "uneven" and straight(x)]
    st = [x for x in tr if x["terrain"] == "stairs" and straight(x) and float(x["cmd_vx"]) > 0]
    return dict(
        falls_flat=sum(x["fell"] == "True" for x in fl),
        falls_terrain=sum(x["fell"] == "True" for x in tr),
        fell=[f'{x["terrain"]} {x["axis"]} vx={x["cmd_vx"]} vy={x["cmd_vy"]} wz={x["cmd_wz"]}' for x in fl + tr if x["fell"] == "True"],
        top_flat=max(float(x["vx_mean"]) for x in fz),
        top_uneven=max(float(x["vx_mean"]) for x in un),
        at_cmd4=[float(x["vx_mean"]) for x in fz if float(x["cmd_vx"]) == 4][0],
        yaw_err_sprint=sum(float(x["yaw_err_rms"]) for x in hi) / len(hi),
        stairs_ascent=sum(float(x["ascent_m"]) for x in st) / len(st),
        tau_leg=max(float(x["leg_tau_peak"]) for x in fl),
        tau_wheel=max(float(x["wheel_tau_peak"]) for x in fl),
    )


if __name__ == "__main__":
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "results/official_eval")
    names = sorted(p.name[: -len("_flat_runs.csv")] for p in folder.glob("*_flat_runs.csv"))
    print("| policy | falls flat / terrain | top speed flat / uneven (m/s) | speed at a 4 m/s command | yaw-rate error 5-8 m/s (rad/s) | stairs ascent avg (m) | peak torque leg / wheel (N m) |")
    print("|---|---|---|---|---|---|---|")
    for n in names:
        s = summary(folder, n)
        print(f'| {n} | {s["falls_flat"]} / {s["falls_terrain"]} | {s["top_flat"]:.2f} / {s["top_uneven"]:.2f} | {s["at_cmd4"]:.2f} | '
              f'{s["yaw_err_sprint"]:.2f} | {s["stairs_ascent"]:.2f} | {s["tau_leg"]:.1f} / {s["tau_wheel"]:.1f} |')
    for n in names:
        s = summary(folder, n)
        if s["fell"]:
            print(f'\n{n} falls: ' + "; ".join(s["fell"]))

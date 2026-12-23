"""Embed the stage 2 figures into the report page.

usage: python build_stage2_report.py <src.html> <figures dir> <out.html>
"""
import base64, re, sys

ALT = {
    "f01_world_draws": "Histograms of the drawn slope, payload, grip, motor strength and command",
    "f02_speed_vs_command": "Achieved speed against commanded speed for 400 episodes",
    "f03_slope_fix": "Gravity reading against slope before and after the slope fix",
    "f04_r2_heatmap": "R squared for each guessed value by history length and command input",
    "f05_e10_vs_e13": "R squared per value in run E10 and run E13",
    "f06_history_length": "R squared against history length for six values",
    "f07_coverage": "Share of truths inside one spread per value, with the honest band",
    "f08_physics_vs_network": "R squared of hand formulas and of the learned guesser",
    "f09_payload_effort": "Mean knee effort per episode against payload, coloured by slope",
    "f10_designs": "Relative error of three input designs with seed spread",
    "f11_real_robot": "R squared and honesty of the spread with real-robot problems",
    "f12_contact_push": "Wheel contact share and body speed response to pushes",
    "f13_speed_by_slope": "Achieved speed against command coloured by slope",
    "f14_driver_falls": "Share of episodes that fell, by push type, clean and with real-robot problems",
}
src, figs, out = sys.argv[1], sys.argv[2], sys.argv[3]
html = open(src, encoding="utf-8").read()


def embed(m):
    name = m.group(1)
    data = base64.b64encode(open(f"{figs}/{name}.png", "rb").read()).decode()
    return f'<img alt="{ALT.get(name, name)}" src="data:image/png;base64,{data}">'


html, n = re.subn(r"\{\{img:([a-z0-9_]+)\}\}", embed, html)
open(out, "w", encoding="utf-8").write(html)
print(f"embedded {n} figures -> {out} ({len(html) / 1e6:.2f} MB)")

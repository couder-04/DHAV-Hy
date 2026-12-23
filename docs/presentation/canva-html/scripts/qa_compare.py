#!/usr/bin/env python3
"""Compare HTML slide screenshots with available Canva reference renders."""

import json
from pathlib import Path

from PIL import Image, ImageChops, ImageStat

ROOT = Path(__file__).resolve().parents[1]
REFS = ROOT / "references"
HTML = ROOT / "qa" / "html"
OUT = ROOT / "qa"


def main():
    rows = []
    for ref_path in sorted(REFS.glob("thumb_*.png")):
        n = int(ref_path.stem.split("_")[1])
        html_path = HTML / f"slide_{n:02d}.png"
        if not html_path.exists():
            continue
        ref = Image.open(ref_path).convert("RGB")
        html = Image.open(html_path).convert("RGB").resize(ref.size, Image.Resampling.LANCZOS)
        diff = ImageChops.difference(ref, html)
        mean = sum(ImageStat.Stat(diff).mean) / 3
        rows.append({"slide": n, "mean_abs_diff": round(mean, 2), "reference": list(ref.size)})
        canvas = Image.new("RGB", (ref.size[0], ref.size[1] * 2))
        canvas.paste(ref, (0, 0))
        canvas.paste(html, (0, ref.size[1]))
        canvas.save(OUT / f"compare_{n:02d}.png")
    report = {
        "slides_rendered": len(list(HTML.glob("slide_*.png"))),
        "references_compared": len(rows),
        "comparisons": rows,
    }
    (OUT / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

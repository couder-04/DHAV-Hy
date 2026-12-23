#!/usr/bin/env python3
"""Build per-slide manifests from the extracted Canva document."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "source" / "document.json"
OUT = ROOT / "manifests"


def media_id(ref):
    if isinstance(ref, dict):
        return ref.get("A")
    return None


def element_manifest(el, index):
    kind = el.get("A?")
    item = {
        "index": index,
        "type": kind,
        "id": el.get("_"),
        "y": el.get("A", 0),
        "x": el.get("B", 0),
        "width": el.get("D", 0),
        "height": el.get("C", 0),
        "rotation": el.get("E", 0) or 0,
        "transparency": el.get("F", 0) or 0,
        "source": el,
    }
    if kind == "K":
        content = ((el.get("a") or {}).get("C") or {})
        item["text"] = "".join(content.get("A") or [])
    elif kind == "I":
        fill = (el.get("a") or {}).get("B") or {}
        video = (el.get("a") or {}).get("I") or {}
        item["media"] = media_id(fill.get("I")) or media_id(fill.get("A"))
        item["video"] = video.get("A")
    return item


def background_of(page):
    if page.get("w") and page["w"].get("A"):
        return page["w"]["A"][0]
    if isinstance(page.get("D"), dict) and page["D"].get("B"):
        return page["D"]
    return None


def main():
    doc = json.loads(DOC.read_text())
    pages = doc["document"]["draft"]["content"]["A"]
    size = doc["document"]["draft"]["content"]["C"]
    OUT.mkdir(parents=True, exist_ok=True)
    index = []
    for i, page in enumerate(pages, start=1):
        bg = background_of(page)
        manifest = {
            "slide": i,
            "width": size["A"],
            "height": size["B"],
            "notes": page.get("F") or "",
            "background": bg,
            "elements": [element_manifest(el, n) for n, el in enumerate(page.get("E") or [])],
        }
        path = OUT / f"slide_{i:02d}.json"
        path.write_text(json.dumps(manifest, ensure_ascii=False))
        title = ""
        for el in manifest["elements"]:
            if el.get("text"):
                title = el["text"].strip().split("\n")[0][:80]
                break
        index.append({"slide": i, "title": title, "elements": len(manifest["elements"])})
    (OUT / "index.json").write_text(json.dumps(index, indent=2, ensure_ascii=False))
    print(f"wrote {len(pages)} manifests")


if __name__ == "__main__":
    main()

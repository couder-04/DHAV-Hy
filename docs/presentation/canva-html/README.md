# DHAV-Hy presentation as HTML

The Canva design `okay.pptx` (79 slides, 1920×1080) is reconstructed as a React + Vite presentation.

## Run

```bash
cd canva_html/app
npm install
npm run dev
```

Open the local URL. Arrow keys, Page Up/Down, and the numbered buttons change slides. Click a video to play or pause it.

QA mode renders one slide at its original size:

```
/?slide=1&qa=1
```

## Pipeline outputs

- `source/document.json` — extracted design document
- `assets/` — original images, SVG equations, videos, and poster frames
- `fonts/` — original font files
- `manifests/` — per-slide JSON manifests
- `references/` — Canva page renders used for visual comparison
- `qa/html/` — Playwright screenshots of every HTML slide
- `qa/compare_*.png` — reference above, HTML below

Canva PPTX download requires a signed-in account, so extraction used the live design document, original media files, and original fonts. Slides are HTML text, SVG shapes, extracted images, HTML tables, and an editable chart. Full-slide screenshots are not used as slide content.

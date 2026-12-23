# 5709 Report Templates — Figma plugin

Builds the report design templates in one run, inside Figma, without the MCP connector (so the Starter-plan limit doesn't apply).

## Run it (Figma desktop app)
1. Open the **dark** file in the Figma desktop app.
2. Menu → **Plugins → Development → Import plugin from manifest…** and choose `manifest.json` in this folder.
3. Menu → **Plugins → Development → 5709 Report Templates**. It takes a minute or two (~20,000 layers).
4. When it finishes, Figma shows a message and opens the page **5709 · 00 Design Research**.

## What it creates (12 new pages)
- `5709 · 00 Design Research`: brief, brand, sampled palette, typography, A4 grid, constraints, outline-to-page map, one card per direction, and a **Build & QA report**.
- `5709 · 01 Components (header + footer)`: one Header and one Footer component per design. Header has the text property **Section**; Footer has **Page**.
- `5709 · D01 …` to `5709 · D10 …`: 13 A4 pages each (cover, contents with lists of figures and tables, 10 main pages, references + declarations).

Existing pages (e.g. Page 1) are not touched. **Re-running deletes and rebuilds only pages whose names start with `5709 · `**, so rename a page first if you've edited it and want to keep it.

## Font
Uses **Helvetica** if your Mac has it (it does by default). If not, it falls back to Helvetica Neue, Arimo, Arial, then Inter, and says which on the research page.

## Checking
The plugin checks every page itself (text past the page edge, overlapping text, content that didn't fit) and writes the results to the **Build & QA report** card. Spot-check a cover and a body page per design anyway. Soft blurs on the D09 glass cover only appear in Figma.

`previews/` has offline renders of what the plugin produces.

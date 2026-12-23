"""Build the design page (one HTML file) from the markdown sources in pulsar/design.
usage: python3 build_page.py <output.html>"""
import re, sys, glob, os, html, markdown
D = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/"
STYLE = r"""
/* Layout: one reading column. A row of tabs switches between notes, ledger and logs. */
:root{
  --bg:#f3f5f4; --panel:#ffffff; --ink:#16211f; --muted:#5b6966; --line:#d3dad8; --code-bg:#e8eceb;
  --accent:#0b6b62; --on-accent:#ffffff;
  --warn:#8a5a00; --warn-bg:#f7e7c2; --good:#1d6b34; --good-bg:#d5eedc;
  --disp:"IBM Plex Sans Condensed","Arial Narrow",Arial,sans-serif;
  --body:"IBM Plex Sans",system-ui,-apple-system,"Segoe UI",sans-serif;
  --mono:"IBM Plex Mono",ui-monospace,Menlo,Consolas,monospace;
}
@media (prefers-color-scheme: dark){ :root:not([data-theme="light"]){
  --bg:#101615; --panel:#18201f; --ink:#e6ecea; --muted:#96a5a1; --line:#2c3836; --code-bg:#222c2a;
  --accent:#4fc4b6; --on-accent:#06211e;
  --warn:#f0c66a; --warn-bg:#43340f; --good:#86d79b; --good-bg:#173a22; color-scheme:dark } }
:root[data-theme="dark"]{
  --bg:#101615; --panel:#18201f; --ink:#e6ecea; --muted:#96a5a1; --line:#2c3836; --code-bg:#222c2a;
  --accent:#4fc4b6; --on-accent:#06211e;
  --warn:#f0c66a; --warn-bg:#43340f; --good:#86d79b; --good-bg:#173a22; color-scheme:dark }
body{background:var(--bg);color:var(--ink);font-family:var(--body);font-size:15.5px;line-height:1.6}
.wrap{max-width:900px;margin:0 auto;padding-block:28px 72px;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}
main{min-width:0;display:flex;flex-direction:column;gap:18px}
.eyebrow{font-family:var(--mono);font-size:12px;letter-spacing:.08em;text-transform:uppercase;color:var(--muted)}
header h1{font-family:var(--disp);font-weight:600;font-size:32px;line-height:1.1;margin:8px 0 0;text-wrap:balance}
.tabs{display:flex;flex-wrap:wrap;gap:6px;border-bottom:1px solid var(--line);padding-bottom:12px}
.tabs a{font:500 14px var(--body);color:var(--ink);background:var(--panel);border:1px solid var(--line);padding:6px 12px;border-radius:3px;text-decoration:none}
.tabs a.on{background:var(--accent);color:var(--on-accent);border-color:var(--accent)}
.tabs a:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.view{min-width:0}
.view+.view{border-top:3px solid var(--ink);margin-top:28px;padding-top:8px}
.js .view+.view{border-top:0;margin-top:0;padding-top:0}
.view h1{font-family:var(--disp);font-weight:600;font-size:27px;line-height:1.15;margin:6px 0 10px;text-wrap:balance}
.view h2{font-family:var(--disp);font-weight:600;font-size:22px;line-height:1.2;margin:34px 0 10px;text-wrap:balance}
.view h3{font-size:16.5px;font-weight:600;margin:26px 0 8px;text-wrap:balance}
.view p,.view ul,.view ol{max-width:72ch;margin:0 0 12px}
.view ul,.view ol{padding-left:1.3em}
.view li{margin-bottom:4px}
a{color:var(--accent)}
code{font-family:var(--mono);font-size:.87em;background:var(--code-bg);padding:1px 4px;border-radius:2px;overflow-wrap:anywhere}
pre{background:var(--panel);border:1px solid var(--line);padding:12px 14px;overflow-x:auto;font:13.5px/1.55 var(--mono);margin:0 0 14px}
pre.mermaid{border:0;background:transparent;padding:0;text-align:center}
pre code{background:transparent;padding:0;font-size:inherit;overflow-wrap:normal}
.scroll{overflow-x:auto;background:var(--panel);border:1px solid var(--line);margin:0 0 16px}
table{border-collapse:collapse;width:100%;font-size:14px;line-height:1.45;font-variant-numeric:tabular-nums}
th,td{padding:7px 11px;text-align:left;border-bottom:1px solid var(--line);vertical-align:top}
tr:last-child td{border-bottom:0}
thead th{font-family:var(--mono);font-size:11.5px;font-weight:500;letter-spacing:.04em;text-transform:uppercase;color:var(--muted)}
.st{font-family:var(--mono);font-size:12px;font-weight:500;padding:1px 6px;border-radius:2px;white-space:nowrap}
.st-decided{background:var(--good-bg);color:var(--good)} .st-draft{background:var(--warn-bg);color:var(--warn)}
@media (max-width:600px){header h1{font-size:26px}.view h1{font-size:23px}.view h2{font-size:20px}}
"""
def conv(path):
    h = markdown.Markdown(extensions=["tables", "sane_lists", "fenced_code"]).convert(open(path).read())
    h = re.sub(r'<pre><code class="language-mermaid">(.*?)</code></pre>', lambda m: '<pre class="mermaid">' + m.group(1) + '</pre>', h, flags=re.S)
    h = h.replace("<table>", '<div class="scroll"><table>').replace("</table>", "</table></div>")
    h = re.sub(r"<td>(decided[^<]*)</td>", r'<td><span class="st st-decided">\1</span></td>', h)
    h = re.sub(r"<td>(draft[^<]*)</td>", r'<td><span class="st st-draft">\1</span></td>', h)
    return h
views = [("pipeline", "Pipeline", D + "PIPELINE.md")]
for f in sorted(glob.glob(D + "stages/*.md")):
    n = int(os.path.basename(f)[:2]); views.append((f"stage-{n}", f"Stage {n}", f))
for f in sorted(glob.glob(D + "notes/*.md")):
    n = int(os.path.basename(f)[:2]); views.append((f"note-{n}", f"Note {n}", f))
views += [("ledger", "Ledger", D + "LEDGER.md"), ("values", "Values", D + "VALUES.md"), ("rewards", "Rewards", D + "REWARDS.md"), ("discussions", "Discussions", D + "DISCUSSION_LOG.md"),
          ("experiments", "Experiments", D + "EXPERIMENT_LOG.md")]
tabs = "".join(f'<a href="#{i}" data-v="{i}">{html.escape(l)}</a>' for i, l, _ in views)
secs = "".join(f'<section class="view" id="{i}">{conv(p)}</section>' for i, l, p in views)
page = f"""<title>Pulsar Design Notes</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Condensed:wght@500;600&family=IBM+Plex+Sans:ital,wght@0,400;0,500;0,600;1,400&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>{STYLE}</style>
<div class="wrap"><main>
<header><div class="eyebrow">Pulsar · redesign from scratch · started 14 Nov 2026</div>
<h1>Design notes, ledger and logs</h1></header>
<nav class="tabs" id="tabs" aria-label="Sections">{tabs}</nav>
{secs}
</main></div>
<script>
document.documentElement.classList.add("js");
const views=[...document.querySelectorAll(".view")], tabs=[...document.querySelectorAll("#tabs a")];
function show(){{ let id=location.hash.slice(1); if(!views.some(v=>v.id===id)) id=views[0].id;
  views.forEach(v=>v.hidden=v.id!==id); tabs.forEach(a=>a.classList.toggle("on",a.dataset.v===id)); }}
addEventListener("hashchange",()=>{{show();scrollTo(0,0)}}); show();
</script>"""
open(sys.argv[1], "w").write(page); print(len(page), [v[0] for v in views])

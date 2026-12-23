"""Build the S4 review-reports page (one HTML file) from the review Markdown files.

usage: python3 tools/build_s4_reports.py   (writes design/reports/s4_reviews.html)
"""

import html
import re
from pathlib import Path

from markdown_it import MarkdownIt

DESIGN_DIR = Path(__file__).resolve().parents[1]
REVIEW_DIR = DESIGN_DIR / "experiments" / "s4_policy_review_2026-11-29"
OUT_PATH = DESIGN_DIR / "reports" / "s4_reviews.html"

# (group, token, label, owner line, path relative to REVIEW_DIR)
REPORTS = [
    ("Overview", "index", "Index and common problems", "design session", "INDEX.md"),
    ("Team policies", "hybrid-gait", "hybrid_gait", "Ajhithesh · reviewed by Codex", "codex/hybrid_gait.md"),
    ("Team policies", "beta8", "beta8 (sim2real-or-real2sim)", "Sai · Claude", "claude/s2r_beta8.md"),
    ("Team policies", "s2r-main", "sim2real-or-real2sim main", "Sai · Claude", "claude/s2r_main.md"),
    ("Team policies", "stage2-policy", "stage2-policy", "Sai · Claude", "claude/stage2-policy.md"),
    ("Team policies", "saipipeline1", "saipipeline1", "Sai · Claude", "claude/saipipeline1.md"),
    ("Team policies", "q1106", "12 Nov submission (1106)", "Sai · Claude", "claude/quadruped-1106-submission.md"),
    ("Team policies", "stable-mk7", "stable_mk7", "Deepak · Codex", "codex/stable_mk7.md"),
    ("Team policies", "him-ppo", "HIM-PPO", "Deepak · Claude", "claude/deepak_HIM-PPO.md"),
    ("Team policies", "rma", "RMA", "Rudraneel · Claude", "claude/RMA.md"),
    ("Team policies", "sim2real-policy", "sim2real-policy", "Rudraneel · Claude", "claude/sim2real-policy.md"),
    ("Team policies", "lateral", "thou_shall_move_laterally", "Rudraneel · Claude", "claude/thou_shall_move_laterally.md"),
    ("Team policies", "part-train", "part_train", "Parth · Claude", "claude/part_train.md"),
    ("Team policies", "train-fast", "train_fast", "Parth · Claude", "claude/train_fast.md"),
    ("Team policies", "dark", "dark 62d9c6a (21 Nov submission)", "team · Claude", "claude/dark_62d9c6a.md"),
    ("Param runs", "t18-why", "Why the t18 runs failed", "design session", "param/t18_why.md"),
    ("Param runs", "t18-sf", "t18-sf runs (18 arms)", "agy", "param/agy_t18-sf.md"),
    ("Param runs", "t18-rc", "t18-rc runs (round C)", "agy", "param/agy_t18-rc.md"),
    ("Param runs", "own-summary", "Own PARAM: summary", "design session", "param/own_param_summary.md"),
    ("Param runs", "own-param", "Own PARAM: full review", "agy", "param/agy_own_param.md"),
    ("Literature", "lit-claude", "How to train S4 (checked sources)", "Claude helper, web-checked", "literature/claude_lit.md"),
    ("Literature", "lit-agy", "How to train S4 (second opinion)", "agy, from memory", "literature/agy_lit.md"),
    ("Literature", "behaviours", "Behaviours a robot dog must show", "agy", "literature/agy_behaviours.md"),
]

STYLE = """
/* Layout: a fixed list of reports on the left (top on phones), one report at a time on the right. */
:root{
  --bg:#f3f5f4; --panel:#ffffff; --ink:#16211f; --muted:#5b6966; --line:#d3dad8; --code:#e8eceb;
  --accent:#0b6b62; --on-accent:#ffffff; --warn:#8a5a00; --warn-bg:#f7e7c2;
  --disp:"IBM Plex Sans Condensed","Arial Narrow",Arial,sans-serif;
  --body:"IBM Plex Sans",system-ui,-apple-system,"Segoe UI",sans-serif;
  --mono:"IBM Plex Mono",ui-monospace,Menlo,Consolas,monospace;
}
@media (prefers-color-scheme: dark){ :root:not([data-theme="light"]){
  --bg:#101615; --panel:#18201f; --ink:#e6ecea; --muted:#96a5a1; --line:#2c3836; --code:#222c2a;
  --accent:#4fc4b6; --on-accent:#06211e; --warn:#f0c66a; --warn-bg:#43340f; color-scheme:dark } }
:root[data-theme="dark"]{
  --bg:#101615; --panel:#18201f; --ink:#e6ecea; --muted:#96a5a1; --line:#2c3836; --code:#222c2a;
  --accent:#4fc4b6; --on-accent:#06211e; --warn:#f0c66a; --warn-bg:#43340f; color-scheme:dark }
body{background:var(--bg);color:var(--ink);font-family:var(--body);font-size:15px;line-height:1.6}
.wrap{max-width:1200px;margin:0 auto;padding-block:24px 64px;
  padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px));
  display:grid;grid-template-columns:260px minmax(0,1fr);gap:28px}
header{grid-column:1/-1;display:flex;flex-direction:column;gap:6px}
.eyebrow{font:500 12px var(--mono);letter-spacing:.08em;text-transform:uppercase;color:var(--muted)}
h1{font:600 30px/1.1 var(--disp);margin:0;text-wrap:balance}
.lead{margin:0;color:var(--muted);max-width:70ch}
.notes{grid-column:1/-1;background:var(--warn-bg);color:var(--ink);border-radius:4px;padding:12px 16px}
.notes b{color:var(--warn)}
.notes ul{margin:6px 0 0;padding-left:20px}
nav{position:sticky;top:12px;align-self:start;display:flex;flex-direction:column;gap:14px;max-height:calc(100vh - 24px);overflow:auto}
nav h2{font:500 12px var(--mono);letter-spacing:.08em;text-transform:uppercase;color:var(--muted);margin:0 0 4px}
nav button{display:block;width:100%;text-align:left;background:none;border:0;border-left:2px solid var(--line);
  color:var(--ink);font:14px/1.35 var(--body);padding:5px 10px;cursor:pointer}
nav button small{display:block;color:var(--muted);font-size:12px}
nav button[aria-current="true"]{border-left-color:var(--accent);background:var(--panel);font-weight:600}
nav button:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
main{min-width:0}
article{background:var(--panel);border:1px solid var(--line);border-radius:4px;padding:20px 24px;min-width:0}
article .meta{font:12px var(--mono);color:var(--muted);margin-bottom:8px}
article h1{font-size:24px;margin:0 0 10px}
article h2{font:600 20px/1.25 var(--disp);margin:26px 0 8px;text-wrap:balance}
article h3,article h4{font:600 16px/1.3 var(--disp);margin:20px 0 6px}
article p,article li{max-width:80ch}
article code{font:13px var(--mono);background:var(--code);padding:1px 4px;border-radius:3px;overflow-wrap:anywhere}
article pre{background:var(--code);padding:10px 12px;border-radius:4px;overflow-x:auto}
article pre code{background:none;padding:0}
article a{color:var(--accent)}
.tw{overflow-x:auto;margin:10px 0}
article table{border-collapse:collapse;font-size:13.5px;font-variant-numeric:tabular-nums}
article th,article td{border:1px solid var(--line);padding:5px 8px;text-align:left;vertical-align:top}
article th{background:var(--code)}
@media (max-width:820px){ .wrap{grid-template-columns:1fr} nav{position:static;max-height:none}
  nav .grp{display:flex;flex-wrap:wrap;gap:4px} nav h2{width:100%} nav button{width:auto;border:1px solid var(--line);border-radius:3px}
  nav button small{display:none} article{padding:16px} }
@media (prefers-reduced-motion: reduce){ *{scroll-behavior:auto} }
"""

NOTES = """
<div class="notes"><b>Read these first.</b>
<ul>
<li>Each review was written by one reviewer (Codex, Claude or agy). The design session checked the main claims only:
our 21 Nov gains, the best DAgger student's numbers, the t18 analysis and the self-collision setting.</li>
<li><b>Gains:</b> several reviews say "the rules forbid changing gains". The organisers said on 14 Nov that kp and kd
may change (wheel kd at most 1.5), but the final test uses the official actuator values by default. So a changed kd
is a mismatch risk, not clearly a rule break.</li>
<li><b>Switching:</b> several reviews call switching between networks a rule risk. Our reading (D56): switching inside
one TorchScript file is allowed; switching between two separate files is not.</li>
<li><b>agy literature</b> cites from memory (marked UNSURE). The Claude literature report checked every source on the web.</li>
<li>Labels inside the reports: FACT = seen in code or logs, CLAIM = only in a README, GUESS = the reviewer's inference.</li>
</ul></div>
"""

SCRIPT = """
<script>
const buttons=[...document.querySelectorAll('nav button')];
function show(token){
  const target=document.getElementById('r-'+token)?token:'index';
  document.querySelectorAll('article').forEach(a=>a.hidden=a.id!=='r-'+target);
  buttons.forEach(b=>b.setAttribute('aria-current',b.dataset.r===target?'true':'false'));
}
buttons.forEach(b=>b.addEventListener('click',()=>{show(b.dataset.r);try{history.replaceState(null,'','#'+b.dataset.r)}catch(e){};window.scrollTo(0,0)}));
show((location.hash||'#index').slice(1));
</script>
"""


def render(markdown_text: str) -> str:
    parser = MarkdownIt("commonmark", {"html": False}).enable("table").enable("strikethrough")
    body = parser.render(markdown_text)
    return re.sub(r"<table>(.*?)</table>", r'<div class="tw"><table>\1</table></div>', body, flags=re.S)


def main() -> None:
    nav_parts, article_parts, group = [], [], None
    for group_name, token, label, owner, rel_path in REPORTS:
        if group_name != group:
            if group is not None:
                nav_parts.append("</div>")
            nav_parts.append(f'<div class="grp"><h2>{html.escape(group_name)}</h2>')
            group = group_name
        nav_parts.append(f'<button type="button" data-r="{token}">{html.escape(label)}'
                         f'<small>{html.escape(owner)}</small></button>')
        text = (REVIEW_DIR / rel_path).read_text()
        article_parts.append(f'<article id="r-{token}" hidden><div class="meta">{html.escape(owner)} · '
                             f'{html.escape(rel_path)}</div>{render(text)}</article>')
    nav_parts.append("</div>")
    page = (
        "<title>S4 Review Reports</title>\n"
        '<meta name="claude:viewport-fit-sides" content="cover">\n'
        '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500'
        '&family=IBM+Plex+Sans+Condensed:wght@600&family=IBM+Plex+Sans:wght@400;600&display=swap">\n'
        f"<style>{STYLE}</style>\n<div class=\"wrap\">\n<header><span class=\"eyebrow\">Pulsar · Stage 4 · 29 Nov 2026"
        "</span><h1>S4 Review Reports</h1><p class=\"lead\">Every team policy, our param training runs and the "
        "literature, reviewed for the design of Stage 4 (Move). One report at a time; pick one on the left.</p>"
        f"</header>\n{NOTES}\n<nav aria-label=\"Reports\">{''.join(nav_parts)}</nav>\n<main>{''.join(article_parts)}"
        f"</main>\n</div>\n{SCRIPT}"
    )
    OUT_PATH.write_text(page)
    print(OUT_PATH, len(page.encode()))


if __name__ == "__main__":
    main()

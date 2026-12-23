"""Rebuild one page series (e.g. Stage 2 "s2", Worlds "w") inside reports/pipeline_explainer.html.

Each series is an overview section (id = prefix) plus ordered sub-pages (id = prefix-name), each with a back
button, a "page i of n" crumb, a title, a body and prev/next buttons. This tool reads the current pages back out
of the HTML, lets you insert or replace pages, and writes the whole series again with fresh numbering and links.

usage (python):
    from explainer_series import load, rebuild
    pages = load("s2")                      # [(id, title, body), ...] in current order
    pages.insert(k, ("s2-new", "Title", body_html))
    rebuild("s2", pages)
"""
import re
from pathlib import Path

HTML = Path(__file__).resolve().parents[1] / "reports" / "pipeline_explainer.html"
SERIES = {  # prefix -> (back label, crumb label, overview series heading)
    "s2": ("← Stage 2 · Feel the world", "Stage 2", "The series, one idea per page"),
    "w": ("← Worlds & ranges", "Worlds", "The series, one idea per page"),
}
SEC = r'\n?<section class="tab" id="({p}-[a-z0-9]+)" hidden>(.*?)</section>'


def load(prefix):
    src = HTML.read_text()
    out = []
    for pid, inner in re.findall(SEC.format(p=re.escape(prefix)), src, flags=re.S):
        title = re.search(r"<h2>(.*?)</h2>", inner, flags=re.S).group(1)
        body = inner.split("</h2>", 1)[1].rsplit('<div class="pn">', 1)[0].strip()
        out.append((pid, title, body))
    return out


def rebuild(prefix, pages):
    back, crumb, heading = SERIES[prefix]
    src = HTML.read_text()
    first = re.search(SEC.format(p=re.escape(prefix)), src, flags=re.S)
    src = re.sub(SEC.format(p=re.escape(prefix)), "", src, flags=re.S)
    ids, n, secs = [p[0] for p in pages], len(pages), []
    for i, (pid, title, body) in enumerate(pages):
        prev = f'<button class="go" data-go="{ids[i-1]}">← {pages[i-1][1]}</button>' if i else "<span></span>"
        nxt = f'<button class="go" data-go="{ids[i+1]}">{pages[i+1][1]} →</button>' if i < n - 1 else "<span></span>"
        secs.append(f'\n<section class="tab" id="{pid}" hidden>\n<button class="back" data-go="{prefix}">{back}</button>\n'
                    f'<span class="crumb">{crumb} · page {i+1} of {n}</span>\n<h2>{title}</h2>\n{body}\n'
                    f'<div class="pn">{prev}{nxt}</div>\n</section>')
    # pages go back where the series was; the overview's series list is regenerated
    at = first.start() if first else src.index("</main>")
    src = src[:at] + "".join(secs) + src[at:]
    series = "".join(f'<button class="go" data-go="{pid}">{i+1}. {t}</button>\n' for i, (pid, t, _) in enumerate(pages))
    ov = re.search(rf'(<section class="tab" id="{prefix}" hidden>.*?<div class="deeper"><span class="crumb">[^<]*</span>\n)(.*?)(</div>)',
                   src, flags=re.S)
    src = src[:ov.start(2)] + series + src[ov.end(2):]
    HTML.write_text(src)
    return n

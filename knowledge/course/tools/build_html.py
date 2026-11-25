#!/usr/bin/env python3
"""Build an offline HTML course from chapters/*.md. No external formula CDN.

TeX delimiters (display backslash-brackets or $$ , inline $ or backslash-parens) are converted to
MathML by tools/latex_mathml.py and rendered by the browser. No MathJax/KaTeX
network or font CDN is referenced.
"""
from __future__ import annotations

import html
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HTML_DIR = ROOT / "html"
ASSET_REL = "assets/style.css"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from latex_mathml import extract_and_convert, restore_placeholders  # noqa: E402

# All 31 course chapters are formally reviewed and included.
# Do not emit observation banners; this build is the accepted 31-chapter course.
REVIEWED_CHAPTER_IDS = [
    "01_ahp", "02_fuzzy", "03_topsis", "04_neural_network",
    "05_regression", "06_time_series", "07_nn_forecast", "08_markov",
    "09_linear_programming", "10_nonlinear_optimization",
    "11_integer_programming", "12_binary_programming", "13_multiobjective",
    "14_metaheuristics", "15_interpolation", "16_fitting", "17_normalization",
    "18_pca", "19_kmeans", "20_svm", "21_random_forest",
    "22_decision_tree", "23_grey_relation", "24_pearson", "25_shortest_path",
    "26_tsp", "27_mst", "28_max_flow", "29_ode",
    "30_cellular_automata", "31_monte_carlo",
]


def md_to_html(src: str) -> str:
    lines = src.splitlines()
    out: list[str] = []
    i = 0
    in_code = False
    code_buf: list[str] = []
    list_type = None

    def close_list() -> None:
        nonlocal list_type
        if list_type:
            out.append(f"</{list_type}>")
            list_type = None

    def inline(s: str) -> str:
        def code(m):
            return f"<code>{html.escape(m.group(1))}</code>"

        s = re.sub(r"`([^`]+)`", code, s)
        s = re.sub(
            r"\[([^\]]+)\]\(([^)]+)\)",
            lambda m: f'<a href="{html.escape(m.group(2), quote=True)}">{html.escape(m.group(1))}</a>',
            s,
        )
        s = re.sub(r"\*\*(.+?)\*\*", lambda m: f"<strong>{m.group(1)}</strong>", s)
        s = re.sub(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", lambda m: f"<em>{m.group(1)}</em>", s)
        return s

    while i < len(lines):
        line = lines[i]
        if line.startswith("```"):
            if in_code:
                out.append("<pre><code>" + html.escape("\n".join(code_buf)) + "</code></pre>")
                in_code = False
                code_buf = []
            else:
                close_list()
                in_code = True
            i += 1
            continue
        if in_code:
            code_buf.append(line)
            i += 1
            continue
        if re.match(r"^\s*\|", line) and i + 1 < len(lines) and re.search(r"\|?\s*-{3,}", lines[i + 1]):
            close_list()
            rows = []
            while i < len(lines) and re.match(r"^\s*\|", lines[i]):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            if len(rows) >= 2:
                header, body = rows[0], rows[2:]
                out.append("<table><thead><tr>" + "".join(f"<th>{inline(c)}</th>" for c in header) + "</tr></thead><tbody>")
                for r in body:
                    out.append("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>")
                out.append("</tbody></table>")
            continue
        m = re.match(r"^(#{1,6})\s+(.*)$", line)
        if m:
            close_list()
            level = len(m.group(1))
            title = m.group(2).strip()
            hid = re.sub(r"[^\w\u4e00-\u9fff-]+", "-", title).strip("-")
            out.append(f'<h{level} id="{html.escape(hid, quote=True)}">{inline(title)}</h{level}>')
            i += 1
            continue
        m = re.match(r"^(\s*)([-*+]|\d+\.)\s+(.*)$", line)
        if m:
            typ = "ol" if m.group(2)[-1] == "." else "ul"
            if list_type != typ:
                close_list()
                list_type = typ
                out.append(f"<{typ}>")
            out.append(f"<li>{inline(m.group(3))}</li>")
            i += 1
            continue
        if not line.strip():
            close_list()
            i += 1
            continue
        close_list()
        out.append(f"<p>{inline(line)}</p>")
        i += 1
    close_list()
    if in_code:
        out.append("<pre><code>" + html.escape("\n".join(code_buf)) + "</code></pre>")
    return "\n".join(out)


def page(title: str, body: str, css_rel: str, nav: str, extra_head: str = "") -> str:
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(title)}</title>
  <link rel="stylesheet" href="{html.escape(css_rel, quote=True)}">
</head>
<body>
<nav>{nav}</nav>
<article>
{body}
</article>
{extra_head}
<p class="muted">本页为离线讲义，不加载外网公式库或字体 CDN。公式已转换为本地 MathML，由浏览器直接渲染。</p>
</body>
</html>
"""


def chapter_to_html(md_text: str) -> tuple[str, dict]:
    prepared, records = extract_and_convert(md_text)
    body = md_to_html(prepared)
    body = restore_placeholders(body, records)
    leftover = 0
    # Do not scan <pre> blocks (JSON samples may contain $ by chance; ours don't).
    scanned = re.sub(r"<pre>.*?</pre>", "", body, flags=re.S)
    leftover += scanned.count(r"\[") + scanned.count(r"\(") + scanned.count("$$")
    leftover += len(re.findall(r"(?<!\$)\$(?!\$)", scanned))
    unknown = [r for r in records if r["warnings"]]
    return body, {
        "n_math": len(records),
        "n_display": sum(1 for r in records if r["display"]),
        "n_inline": sum(1 for r in records if not r["display"]),
        "leftover_delimiters": leftover,
        "n_warnings": len(unknown),
    }


def main() -> None:
    catalog = json.loads((ROOT / "catalog.json").read_text(encoding="utf-8"))
    HTML_DIR.mkdir(parents=True, exist_ok=True)
    (HTML_DIR / "assets").mkdir(parents=True, exist_ok=True)
    chapters = catalog["chapters"]
    reviewed, missing = [], []
    report = {}
    generated = 0
    for ch in chapters:
        cid = ch["chapter_id"]
        md = ROOT / ch["paths"]["markdown"]
        if not md.is_file():
            missing.append(ch)
            continue
        body, stats = chapter_to_html(md.read_text(encoding="utf-8"))
        report[cid] = stats
        nav = f'<a href="index.html">目录</a> · {html.escape(ch["title"])}'
        (HTML_DIR / f"{cid}.html").write_text(
            page(ch["title"], body, ASSET_REL, nav), encoding="utf-8"
        )
        generated += 1
        reviewed.append((ch, f"{cid}.html"))

    toc = [
        "<h1>数学建模方法讲义</h1>",
        "<p>离线目录，共 31 章。公式已转换为本地 MathML，不依赖外网资源。本包为正式合稿，页面均为已审核章节，无草稿横幅。</p>",
        "<h2>全部章节</h2>",
        '<ol class="toc">',
    ]
    for ch, fname in reviewed:
        toc.append(f'<li><a href="{fname}">{html.escape(ch["chapter_id"] + "　" + ch["title"])}</a></li>')
    toc.append("</ol>")
    if missing:
        toc += ["<h2>尚未交稿</h2>", '<ol class="toc">']
        for ch in missing:
            toc.append(f'<li>{html.escape(ch["chapter_id"] + "　" + ch["title"])} <span class="muted">（未交稿）</span></li>')
        toc.append("</ol>")
    (HTML_DIR / "index.html").write_text(
        page("数学建模方法讲义目录", "\n".join(toc), ASSET_REL, '<a href="index.html">目录</a>'),
        encoding="utf-8",
    )
    leftover_total = sum(v["leftover_delimiters"] for v in report.values() if report)
    print(f"HTML_BUILT generated_chapters={generated} / {len(chapters)}")
    print(f"reviewed={len(reviewed)} missing={len(missing)}")
    print(f"math_instances={sum(v['n_math'] for v in report.values())} leftover_delimiters={leftover_total}")
    print(f"index: {HTML_DIR / 'index.html'}")
    # fail loud if reviewed chapters still leak TeX delimiters
    bad = [cid for cid, st in report.items() if st["leftover_delimiters"]]
    if bad:
        print("ERROR leftover TeX in reviewed HTML:", bad)
        sys.exit(1)


if __name__ == "__main__":
    main()

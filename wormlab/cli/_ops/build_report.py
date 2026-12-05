"""Report pages in the paper system: a dark opening with the contents, numbered chapters, plates and hairline tables.

The reports named in ``REPORTS`` are written in Markdown under ``docs/`` and turned into a page of the same name that
stands on its own, with the stylesheet and the figures inside it. What the Markdown has to look like:

- ``# title``, then a bold line (the subtitle), an italic line (the same in English) and a quotation whose first line
  is the dateline and whose second is the note shown under the opening;
- a table whose first heading is ``指标`` becomes the strip of key numbers;
- ``## N. title`` begins a chapter, and ``### title`` or a paragraph that is one bold phrase a section within it;
- a picture followed by an italic paragraph is a plate with its caption (an SVG is put into the page itself);
- ``<!-- cards -->`` before a list sets its items side by side, each written ``**name** text``;
- a line of ``---`` ends the body.

Reference documents keep the sidebar layout of ``build_tech_doc``, which also calls this for the reports.
"""
from __future__ import annotations

import html
from pathlib import Path
import re

from wormlab.cli import ROOT

DOCS = ROOT / "docs"
HERE = Path(__file__).resolve().parent
#: The reports, and what a page needs beside its Markdown: a short name for each chapter on the scale at the left edge,
#: the link at the top left, the heading over the strip of numbers, what a card is called, and the closing lines.
REPORTS = {
    "战略与研发规划.md": {
        "ticks": ("结论", "资产与时间", "三条业务线", "竞争", "接口标准", "分层控制", "版本路线", "数据评测", "实物验证", "计划算力", "风险", "来源"),
        "link": ("AsterWorm 0.0.3 里程碑", "AsterWorm模型发布报告.html"),
        "strip": "四个数字",
        "card": "业务线",
        "closing": ("星坞空间 · 战略与研发规划", "Strategy and R&D Plan for Physical-AI Inchworm Robots", "V1 · 2026-11-29", "建议稿，待团队确认"),
    },
}

SCRIPT = """
    (function () {
      var tickLinks = document.querySelectorAll(".left-ticks .tick-link");
      var sections = document.querySelectorAll(".doc-section");
      if ("IntersectionObserver" in window && sections.length > 0) {
        var observer = new IntersectionObserver(function (entries) {
          entries.forEach(function (entry) {
            if (entry.isIntersecting) {
              var id = entry.target.getAttribute("id");
              tickLinks.forEach(function (link) {
                link.classList.toggle("active", link.getAttribute("href") === "#" + id);
              });
            }
          });
        }, { rootMargin: "-22% 0px -65% 0px", threshold: 0.01 });
        sections.forEach(function (sec) { observer.observe(sec); });
      }
    })();
"""


def inline(text):
    """Code spans, bold, italics and links within one block of text. A link to a Markdown file that has a page goes to the page."""
    out = html.escape(text, quote=False)
    out = re.sub(r"`([^`]+)`", r"<code>\1</code>", out)
    out = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", out)
    out = re.sub(r"(?<![*\w])\*([^*]+)\*(?!\*)", r"<em>\1</em>", out)

    def link(m):
        label, url = m.group(1), m.group(2)
        if not url.startswith("http") and url.endswith(".md") and (DOCS / (url[:-3] + ".html")).exists():
            url = url[:-3] + ".html"
        return f'<a href="{url}">{label}</a>'

    return re.sub(r"\[([^\]]+)\]\(([^)]+)\)", link, out)


def cells(row):
    return [c.strip() for c in row.strip().strip("|").split("|")]


def table(lines):
    head, rows = cells(lines[0]), [cells(r) for r in lines[2:]]
    th = "".join(f"<th>{inline(c)}</th>" for c in head)
    body = ""
    for r in rows:
        tds = "".join(f"<td>{'<strong>' + inline(c) + '</strong>' if i == 0 else inline(c)}</td>" for i, c in enumerate(r))
        body += f"              <tr>{tds}</tr>\n"
    return ('      <div class="wide-measure">\n        <div class="table-wrap">\n          <table class="hairline-table">\n'
            f"            <thead><tr>{th}</tr></thead>\n            <tbody>\n{body}            </tbody>\n          </table>\n        </div>\n      </div>\n")


def strip(lines, heading):
    """The table of key numbers as a row of cells; the last is set in the accent colour."""
    rows = [cells(x) for x in lines[2:]]
    out = f'    <div class="wide-measure">\n      <div class="telemetry-strip-title">{html.escape(heading)}</div>\n      <div class="telemetry-grid">\n'
    for i, r in enumerate(rows):
        accent = " sage-accent" if i == len(rows) - 1 else ""
        out += ('        <div class="telemetry-cell">\n'
                f'          <div class="telemetry-k">{inline(r[0])}</div>\n'
                f'          <div class="telemetry-num{accent}">{inline(r[1])}</div>\n'
                f'          <div class="telemetry-desc">{inline(r[2])}</div>\n        </div>\n')
    return out + "      </div>\n    </div>\n"


def figure(path, caption, index):
    """A plate. An SVG goes into the page, its ids made the page's own so that two plates do not answer to one name."""
    source = DOCS / path
    if source.suffix == ".svg":
        shown = source.read_text(encoding="utf-8").strip()
        for name in sorted(set(re.findall(r'id="([^"]+)"', shown))):
            shown = shown.replace(f'id="{name}"', f'id="{name}{index}"').replace(f"url(#{name})", f"url(#{name}{index})")
    else:
        shown = f'<img src="{html.escape(path)}" alt="{html.escape(caption)}">'
    return ('      <figure class="plate-figure wide-measure">\n        <div class="plate-frame">\n'
            f"          {shown}\n        </div>\n"
            f'        <figcaption class="plate-caption">{inline(caption)}</figcaption>\n      </figure>\n')


def cards(items, called):
    out = '      <div class="wide-measure">\n        <div class="arch-grid-3">\n'
    for i, item in enumerate(items, 1):
        m = re.match(r"\*\*(.+?)\*\*\s*(.*)", item)
        out += ('          <div class="arch-cell">\n'
                f'            <span class="arch-idx">{html.escape(called)} {i:02d}</span>\n'
                f"            <h4>{inline(m.group(1))}</h4>\n            <p>{inline(m.group(2))}</p>\n          </div>\n")
    return out + "        </div>\n      </div>\n"


def prose(parts):
    return '      <div class="prose-measure">\n' + "".join(parts) + "      </div>\n" if parts else ""


def chapters(lines, about):
    """The chapters as HTML, and their numbers and titles."""
    out, buf, found, i, plates, sources = [], [], [], 0, 0, False
    listed = re.compile(r"(- |\d+\. )")

    def flush():
        nonlocal buf
        out.append(prose(buf))
        buf = []

    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
        elif line.strip() == "---":
            break
        elif line.startswith("## "):
            flush()
            if found:
                out.append("    </section>\n\n")
            number, title = re.match(r"## (\d+)\. (.+)", line).groups()
            found.append((int(number), title))
            sources = title.startswith("来源")
            out.append(f'    <section class="doc-section" id="sec-{int(number):02d}">\n')
            buf.append(f'        <h2 class="chapter-heading"><span class="ch-num">{number}.0</span>{inline(title)}</h2>\n')
            i += 1
        elif line.startswith("### "):
            buf.append(f'        <h3 class="sub-heading">{inline(line[4:])}</h3>\n')
            i += 1
        elif re.fullmatch(r"\*\*[^*]+\*\*", line.strip()):
            buf.append(f'        <h3 class="sub-heading">{inline(line.strip()[2:-2])}</h3>\n')
            i += 1
        elif line.startswith("!["):
            path = re.match(r"!\[[^\]]*\]\(([^)]+)\)", line).group(1)
            j = i + 1
            while not lines[j].strip():
                j += 1
            flush()
            plates += 1
            out.append(figure(path, lines[j].strip().strip("*"), plates))
            i = j + 1
        elif line.startswith("|"):
            j = i
            while j < len(lines) and lines[j].startswith("|"):
                j += 1
            flush()
            out.append(table(lines[i:j]))
            i = j
        elif line.strip() == "<!-- cards -->":
            j, items = i + 1, []
            while j < len(lines) and lines[j].startswith("- "):
                items.append(lines[j][2:])
                j += 1
            flush()
            out.append(cards(items, about["card"]))
            i = j
        elif listed.match(line):
            tag = "ul" if line.startswith("- ") else "ol"
            j, items = i, []
            while j < len(lines) and listed.match(lines[j]):
                items.append(listed.sub("", lines[j], count=1))
                j += 1
            style = "source-list" if sources else "editorial-list"
            buf.append(f'        <{tag} class="{style}">\n' + "".join(f"          <li>{inline(x)}</li>\n" for x in items) + f"        </{tag}>\n")
            i = j
        else:
            buf.append(f"        <p>{inline(line.strip())}</p>\n")
            i += 1
    flush()
    out.append("    </section>\n")
    return "".join(out), found


def page(markdown, name):
    """The page of the report called ``name``, from its Markdown."""
    about = REPORTS[name]
    stem = name[:-3]
    lines = markdown.splitlines()
    title, subtitle, english = lines[0][2:], lines[2].strip("*"), lines[3].strip("*")
    quoted = [x[2:].strip() for x in lines if x.startswith("> ")]
    # The Markdown opens its note by pointing to the page; on the page itself that sentence has nothing to say.
    note = re.sub(r"^本文是.*?。它在", "本文在", quoted[1])
    first = next(i for i, x in enumerate(lines) if x.startswith("| 指标"))
    last = first
    while lines[last].startswith("|"):
        last += 1
    body, found = chapters(lines[last:], about)
    contents = "".join(
        f'      <a class="toc-row" href="#sec-{n:02d}"><span class="toc-idx">[{n}]</span><span class="toc-leader"></span>'
        f'<span class="toc-name">{html.escape(t)}</span></a>\n' for n, t in found)
    ticks = "".join(
        f'    <a class="tick-link{" active" if n == 1 else ""}" href="#sec-{n:02d}"><span class="tick-bar"></span>'
        f'<span class="tick-label">{n:02d} {about["ticks"][n - 1]}</span></a>\n' for n, _ in found)
    style = (HERE / "report.css").read_text(encoding="utf-8")
    horizon = (HERE / "report_horizon.svg").read_text(encoding="utf-8").strip()
    closing = about["closing"]
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{html.escape(title)} | 星坞空间</title>
  <meta name="description" content="{html.escape(subtitle)}。" />
  <!-- 由 python -m wormlab.cli ops docs 从同名 Markdown 转换得到。改内容请改 Markdown，再运行该工具。 -->
  <style>
{style}  </style>
</head>
<body>

  <header class="hero-space" id="top">

    <div class="hero-topbar">
      <a class="hero-pill" href="{about["link"][1]}">{html.escape(about["link"][0])}</a>
      <span class="hero-wordmark">ASTERWORM</span>
      <a class="hero-pill" href="{stem}.pdf">印本 PDF</a>
    </div>

    <div class="hero-centerpiece">
      <div class="hero-date">{html.escape(quoted[0])}</div>
      <h1 class="hero-title">{html.escape(title)}</h1>
      <p class="hero-subtitle">
        {html.escape(subtitle)}
        <span class="hero-subtitle-en">{html.escape(english)}</span>
      </p>
    </div>

    {horizon}

    <nav class="hero-toc" aria-label="目录">
{contents}    </nav>
  </header>

  <nav class="left-ticks" aria-label="章节刻度索引">
{ticks}  </nav>

  <main class="paper-body">

    <div class="prose-measure">
      <div class="status-note">{inline(note)}</div>
    </div>

{strip(lines[first:last], about["strip"])}
{body}
    <footer class="colophon">
      <div class="serif">
        <strong>{html.escape(closing[0])}</strong><br />
        <span>{html.escape(closing[1])}</span>
      </div>
      <div class="mono colophon-meta">
        <span>{html.escape(closing[2])}</span><br />
        <span>{html.escape(closing[3])}</span>
      </div>
    </footer>

  </main>

  <script>{SCRIPT}  </script>
</body>
</html>
"""


def sources():
    """The Markdown of each report."""
    return tuple(DOCS / name for name in REPORTS)

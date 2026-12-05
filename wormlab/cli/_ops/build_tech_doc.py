"""Turn the Markdown documents listed below into web pages beside them.

A Markdown file is the document; this only lays it out as one web page with
a table of contents. It reads the subset of Markdown those files use and needs
nothing beyond the standard library. `--check` reports whether the pages on
disk are what the Markdown gives, without writing.
"""

import argparse
from html import escape
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

from wormlab.cli import ROOT
from wormlab.i18n import tr
# The specification documents and the long reading documents (the survey), in the standard sidebar layout.
# Flagship standalone HTML showcases/monographs (e.g. 2.0演示.html, AsterWorm*.html)
# have bespoke visual designs and are intentionally excluded from DOCUMENTS so they are
# never overwritten, while still supporting headless PDF rendering via `--pdf`.
DOCUMENTS = tuple(
    ROOT / "docs" / name
    for name in (
        "技术方案.md",
        "行业与技术调研.md",
        "开源空间仿真软件实测.md",
        "2.0研发规划.md",
        "2.0接口规范.md",
        "操作手册.md",
        "模型训练与评测指南.md",
        "训练规模化规划.md",
        "物理AI架构与训练演进决策录.md",
        "真机感知契约与20舱数据工程规划.md",
        "可视化训练与数据飞轮平台方案.md",
        "星地受控自主与任务运控平台方案.md",
        "具身训练全栈开发与术语手册.md",
        "文案修订记录.md",
        "待办.md",
    )
)
DEFAULT_PDF_DOCS = ("AsterWorm训练报告.html", "AsterWorm模型发布报告.html")
#: The index of the documents: written in docs/README.md, and given as docs/index.html to open in a browser.
INDEX_SOURCE = ROOT / "docs" / "README.md"
INDEX_PAGE = ROOT / "docs" / "index.html"

STYLE = """
/* The paper system of the AsterWorm reports (docs/AsterWorm*.html), kept to a sidebar layout for reference documents. */
:root{--bg:#F7F6F2;--paper:#FAF9F5;--ink:#141413;--body:#262523;--mute:#5C5B56;--line:#D8D6CE;--rule:#141413;--accent:#5B8C7A;--code:#EFEEE8;--head:#EFEEE8;
--serif:"Newsreader","Source Serif 4",Georgia,"Noto Serif CJK SC","Source Han Serif SC","Songti SC","STSong",serif;
--sans:"Inter",-apple-system,BlinkMacSystemFont,"PingFang SC","Hiragino Sans GB","Microsoft YaHei","Noto Sans CJK SC",sans-serif;
--mono:"JetBrains Mono","SF Mono","Cascadia Code",Menlo,Consolas,monospace}
@media (prefers-color-scheme:dark){:root{--bg:#121211;--paper:#191917;--ink:#F2F0E8;--body:#DCDAD1;--mute:#A3A198;--line:#35342F;--rule:#8E8C83;--accent:#8FBFAC;--code:#22221F;--head:#22221F}}
*{box-sizing:border-box}
html{scroll-behavior:smooth;scroll-padding-top:20px}
body{margin:0;background:var(--bg);color:var(--body);font:16px/1.84 var(--sans);-webkit-font-smoothing:antialiased;text-rendering:optimizeLegibility}
nav{position:fixed;top:0;left:0;bottom:0;width:280px;overflow-y:auto;padding:28px 14px 40px 24px;border-right:1px solid var(--line);background:var(--paper);font-size:13.5px;line-height:1.5}
nav .mark{font-size:11px;font-weight:700;letter-spacing:.18em;color:var(--mute);margin:0 0 14px}
nav .brand{font-family:var(--serif);font-weight:400;font-size:19px;line-height:1.35;color:var(--ink);margin:0 0 4px}
nav .version{font-family:var(--mono);color:var(--mute);font-size:11.5px;margin:0 0 20px;padding-bottom:16px;border-bottom:1px solid var(--line)}
nav a{display:block;padding:4px 8px 4px 10px;border-left:2px solid transparent;color:var(--body);text-decoration:none}
nav a.sub{padding-left:24px;color:var(--mute);font-size:12.5px}
nav a:hover{color:var(--ink);border-left-color:var(--line)}
nav a.here{color:var(--ink);font-weight:600;border-left-color:var(--accent)}
main{margin-left:280px;padding:56px 56px 120px}
article{max-width:860px;margin:0 auto}
h1,h2,h3{font-family:var(--serif);color:var(--ink);font-weight:400}
h1{font-size:38px;line-height:1.22;margin:0 0 22px;letter-spacing:-.01em}
h2{font-size:27px;line-height:1.32;margin:64px 0 18px;padding-top:22px;border-top:1px solid var(--rule)}
h3{font-size:19.5px;font-weight:500;margin:38px 0 12px}
p{margin:14px 0}
a{color:var(--ink);text-decoration:underline;text-decoration-thickness:1px;text-underline-offset:3px}
a:hover{opacity:.68}
strong{font-weight:650;color:var(--ink)}
code{font:13px/1.5 var(--mono);font-variant-numeric:tabular-nums;background:var(--code);padding:2px 5px}
pre{background:var(--code);border:1px solid var(--line);padding:14px 18px;overflow-x:auto;line-height:1.6}
pre code{background:none;padding:0;font-size:13px}
ul,ol{padding-left:26px;margin:12px 0}
li{margin:5px 0}
.table{overflow-x:auto;margin:22px 0;border:1px solid var(--rule);background:var(--paper)}
table{border-collapse:collapse;width:100%;font-size:14px;line-height:1.65}
th,td{padding:9px 13px;text-align:left;vertical-align:top;border-bottom:1px solid var(--line)}
th+th,td+td{border-left:1px solid var(--line)}
th{background:var(--head);color:var(--ink);font-weight:650;white-space:nowrap;border-bottom:1px solid var(--rule)}
tr:last-child td{border-bottom:0}
figure{margin:30px 0;text-align:center}
figure .shots{display:grid;gap:10px}
figure img{max-width:100%;height:auto;display:block;margin:0 auto;border:1px solid var(--rule);background:var(--paper)}
figcaption{margin:10px auto 0;max-width:680px;color:var(--mute);font-size:13px;line-height:1.62}
@media screen and (max-width:1000px){nav{display:none}main{margin-left:0;padding:28px 20px 80px}}
@page{size:A4;margin:12mm;background:#F7F6F2}
/* Print uses the light tokens whatever the system theme; a hair of side padding keeps table and figure borders inside the page box. */
@media print{:root{--bg:#F7F6F2;--paper:#FAF9F5;--ink:#141413;--body:#262523;--mute:#5C5B56;--line:#D8D6CE;--rule:#141413;--accent:#5B8C7A;--code:#EFEEE8;--head:#EFEEE8}nav{display:none}main{margin:0;padding:0 .4mm}article{max-width:none}body{background:#F7F6F2;color:#262523;font-size:13px;line-height:1.65;-webkit-print-color-adjust:exact;print-color-adjust:exact}h1{font-size:26px;margin-bottom:12px}h2{font-size:18.5px;margin:26px 0 10px;padding-top:10px;break-after:avoid}h3{font-size:15px;margin:18px 0 8px;break-after:avoid}.table{overflow:visible}table{font-size:11px;line-height:1.45;width:100%}th{white-space:normal}th,td{padding:6px 8px;word-break:break-word}pre{overflow:visible;white-space:pre-wrap;word-break:break-all;padding:10px 12px}pre code{font-size:11px}figure,pre,.table{break-inside:avoid}}
"""

SCRIPT = """
const links=[...document.querySelectorAll('nav a[href^="#"]')];
const heads=links.map(a=>document.getElementById(decodeURIComponent(a.hash.slice(1))));
function mark(){let i=0;heads.forEach((h,k)=>{if(h.getBoundingClientRect().top<120)i=k});
links.forEach((a,k)=>a.classList.toggle('here',k===i));
const a=links[i],n=a.parentElement;if(a.offsetTop<n.scrollTop+40||a.offsetTop>n.scrollTop+n.clientHeight-60)n.scrollTop=a.offsetTop-n.clientHeight/2}
addEventListener('scroll',mark,{passive:true});mark();
"""


def inline(text):
    """Code spans, images, links, bold and italics within one block of text."""
    kept = []

    def keep(html):
        kept.append(html)
        return f"\x00{len(kept) - 1}\x00"

    text = re.sub(r"`([^`]+)`", lambda m: keep(f"<code>{escape(m[1])}</code>"), text)
    text = escape(text, quote=False)
    text = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", lambda m: keep(f'<img src="{escape(m[2])}" alt="{escape(m[1])}">'), text)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", lambda m: f'<a href="{escape(m[2])}">{m[1]}</a>', text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"<em>\1</em>", text)
    return re.sub(r"\x00(\d+)\x00", lambda m: kept[int(m[1])], text)


def anchor(title, used):
    """An id for a heading: its section number where it has one."""
    number = re.match(r"(\d+(?:\.\d+)*)\.?\s", title)
    name = "sec-" + number[1].replace(".", "-") if number else "sec-" + re.sub(r"\s+", "-", title.strip())
    while name in used:
        name += "-"
    used.add(name)
    return name


IMAGE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")


def convert(markdown):
    """The body of the page and its headings as (level, id, title)."""
    lines = markdown.splitlines()
    body, headings, used = [], [], set()
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
        elif line.startswith("```"):
            end = next(k for k in range(i + 1, len(lines)) if lines[k].startswith("```"))
            body.append("<pre><code>" + escape("\n".join(lines[i + 1:end]), quote=False) + "</code></pre>")
            i = end + 1
        elif line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            title = line[level:].strip()
            if level == 1:
                body.append(f"<h1>{inline(title)}</h1>")
            else:
                name = anchor(title, used)
                headings.append((level, name, title))
                body.append(f'<h{level} id="{name}">{inline(title)}</h{level}>')
            i += 1
        elif line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([cell.strip() for cell in lines[i].strip().strip("|").split("|")])
                i += 1
            head, rest = rows[0], rows[2:]
            html = "<thead><tr>" + "".join(f"<th>{inline(c)}</th>" for c in head) + "</tr></thead><tbody>"
            html += "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in row) + "</tr>" for row in rest)
            body.append(f'<div class="table"><table>{html}</tbody></table></div>')
        elif re.match(r"(- |\d+\. )", line):
            ordered = line[0].isdigit()
            items = []
            while i < len(lines) and re.match(r"(- |\d+\. )", lines[i]):
                items.append(re.sub(r"^(- |\d+\. )", "", lines[i]))
                i += 1
                # An item may run on over indented lines.
                while i < len(lines) and lines[i].startswith("  ") and lines[i].strip():
                    items[-1] += lines[i].strip()
                    i += 1
            tag = "ol" if ordered else "ul"
            body.append(f"<{tag}>" + "".join(f"<li>{inline(item)}</li>" for item in items) + f"</{tag}>")
        else:
            block = []
            while i < len(lines) and lines[i].strip() and not re.match(r"(```|#|\||- |\d+\. )", lines[i]):
                block.append(lines[i].strip())
                i += 1
            if all(IMAGE.fullmatch(part) for part in block):
                # A paragraph of nothing but images is a figure; an italic paragraph after it is its caption.
                images = [IMAGE.fullmatch(part) for part in block]
                k = i
                while k < len(lines) and not lines[k].strip():
                    k += 1
                caption = images[0][1]
                if k < len(lines) and re.fullmatch(r"\*[^*]+\*", lines[k].strip()):
                    caption, i = lines[k].strip()[1:-1], k + 1
                shots = "".join(f'<a href="{escape(m[2])}"><img src="{escape(m[2])}" alt="{escape(m[1])}"></a>' for m in images)
                if len(images) > 1:
                    shots = f'<div class="shots" style="grid-template-columns:repeat({len(images)},1fr)">{shots}</div>'
                body.append(f"<figure>{shots}<figcaption>{inline(caption)}</figcaption></figure>")
            else:
                body.append(f"<p>{inline(''.join(block))}</p>")
    return "\n".join(body), headings


def page(markdown):
    body, headings = convert(markdown)
    title = next(line[2:].strip() for line in markdown.splitlines() if line.startswith("# "))
    version = re.search(r"对应版本\s*([\d.]+\d)", markdown)
    contents = "".join(f'<a href="#{name}"{" class=sub" if level == 3 else ""}>{escape(text)}</a>' for level, name, text in headings)
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(title)}</title>
<!-- 由 tools/build_tech_doc.py 从同名 Markdown 转换得到。改内容请改 Markdown，再运行该工具。 -->
<style>{STYLE}</style>
</head>
<body>
<nav><p class="mark">WORMLAB</p><p class="brand">{escape(title)}</p><p class="version">{"版本 " + version[1] if version else ""}</p>{contents}</nav>
<main><article>
{body}
</article></main>
<script>{SCRIPT}</script>
</body>
</html>
"""


def index_page(markdown):
    """The index as a page: the sidebar layout, with each link to a Markdown document that has a page pointed at the page."""
    def to_page(match):
        target = match[1]
        if target.endswith(".md") and (INDEX_SOURCE.parent / (target[:-3] + ".html")).is_file():
            target = target[:-3] + ".html"
        return f'href="{target}"'

    # The Markdown tells its reader that a page exists; on the page itself that sentence has nothing to say.
    shown = re.sub(r'<p>[^<]*<a href="index\.html">[^<]*</a>[^<]*</p>\n?', "", page(markdown))
    return re.sub(r'href="(?!https?:|#)([^"]+)"', to_page, shown)


def _find_pdf_browser() -> str | None:
    candidates = [
        shutil.which("msedge"),
        shutil.which("google-chrome"),
        shutil.which("chromium"),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    ]
    for cand in candidates:
        if cand and Path(cand).is_file():
            return str(cand)
    return None


def _make_pdf_temp_dir() -> tempfile.TemporaryDirectory[str]:
    """Scratch space for the browser profile and staged PDF.

    The system temp folder (TMP/TEMP/TMPDIR) is used first; where it is not writable the
    run falls back to the ignored ``local/tmp`` folder in the repository.
    """
    try:
        return tempfile.TemporaryDirectory(prefix="wormlab_pdf_")
    except PermissionError:
        fallback_root = ROOT / "local" / "tmp"
        fallback_root.mkdir(parents=True, exist_ok=True)
        return tempfile.TemporaryDirectory(prefix="wormlab_pdf_", dir=str(fallback_root))


def export_pdf(html_path: Path, pdf_path: Path | None = None) -> Path:
    """使用无头 Chromium/Edge 将已生成的 HTML 技术文档渲染为 A4 矢量 PDF。"""
    browser = _find_pdf_browser()
    if not browser:
        raise RuntimeError("未找到可用于导出 PDF 的 Microsoft Edge 或 Google Chrome 浏览器")
    out_pdf = (pdf_path or html_path.with_suffix(".pdf")).resolve()
    uri = html_path.resolve().as_uri()
    with _make_pdf_temp_dir() as tmp_dir:
        profile_dir = Path(tmp_dir) / "profile"
        profile_dir.mkdir(parents=True, exist_ok=True)
        staged_pdf = Path(tmp_dir) / out_pdf.name
        cmd = [
            browser,
            "--headless",
            "--disable-gpu",
            "--no-first-run",
            "--no-default-browser-check",
            f"--user-data-dir={profile_dir}",
            "--no-pdf-header-footer",
            f"--print-to-pdf={staged_pdf}",
            uri,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
        if res.returncode != 0 or not staged_pdf.is_file() or staged_pdf.stat().st_size == 0:
            raise RuntimeError(f"PDF 导出失败（{html_path.name}）：{res.stderr.strip()}")
        out_pdf.parent.mkdir(parents=True, exist_ok=True)
        try:
            shutil.copyfile(staged_pdf, out_pdf)
        except PermissionError as exc:
            raise RuntimeError(f"目标 PDF 正被其他阅读器占用，请先关闭该文件后重试：{out_pdf}") from exc
    return out_pdf


def _resolve_pdf_sources(raw_items: list[str]) -> list[Path]:
    names = raw_items if raw_items else list(DEFAULT_PDF_DOCS)
    resolved: list[Path] = []
    for item in names:
        cand = Path(item)
        if not cand.is_absolute():
            if (ROOT / cand).is_file():
                cand = ROOT / cand
            else:
                stem = Path(item).stem
                cand = (ROOT / "docs" / f"{stem}.html") if (ROOT / "docs" / f"{stem}.html").is_file() else (ROOT / "docs" / f"{stem}.md")
        if cand.suffix == ".pdf":
            cand = cand.with_suffix(".html") if cand.with_suffix(".html").is_file() else cand.with_suffix(".md")
        if not cand.is_file():
            raise FileNotFoundError(f"未找到待导出文档：{item}")
        resolved.append(cand)
    return resolved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=tr("把 docs 下的 Markdown 文档转成同名网页（可选同步导出 PDF）"))
    parser.add_argument("--check", action="store_true", help=tr("只检查网页是否与 Markdown 一致，不写文件"))
    parser.add_argument("--pdf", nargs="*", metavar="DOC", help=tr("将指定文档（缺省为 AsterWorm 两份报告）同步导出为同名 PDF"))
    args = parser.parse_args(argv)
    stale = 0
    # Reference documents take the sidebar layout here; the reports take the layout of build_report.
    from . import build_report

    # The index goes last: it points at a page only where one has been written.
    for source in (*DOCUMENTS, *build_report.sources(), INDEX_SOURCE):
        target = INDEX_PAGE if source == INDEX_SOURCE else source.with_suffix(".html")
        markdown = source.read_text(encoding="utf-8")
        if source == INDEX_SOURCE:
            wanted = index_page(markdown)
        else:
            wanted = page(markdown) if source in DOCUMENTS else build_report.page(markdown, source.name)
        name = target.relative_to(ROOT)
        if not args.check:
            target.write_text(wanted, encoding="utf-8")
            print(f"已写入 {name}")
        elif not target.is_file() or target.read_text(encoding="utf-8") != wanted:
            print(tr("{name} 与 Markdown 不一致；运行 tools/build_tech_doc.py 更新。", name=name), file=sys.stderr)
            stale += 1
        else:
            print(f"{name} 与 Markdown 一致。")
    if args.pdf is not None and not args.check:
        for src in _resolve_pdf_sources(args.pdf):
            if src.suffix == ".html":
                html_file = src
            else:
                html_file = src.with_suffix(".html")
                if not html_file.is_file() or src in DOCUMENTS:
                    html_file.write_text(page(src.read_text(encoding="utf-8")), encoding="utf-8")
            out_pdf = export_pdf(html_file)
            print(f"已导出 PDF {out_pdf.relative_to(ROOT)} ({out_pdf.stat().st_size // 1024} KB)")
    return 1 if stale else 0


if __name__ == "__main__":
    raise SystemExit(main())
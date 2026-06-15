#!/usr/bin/env python3
"""Render docs/*.md to styled HTML and print each to PDF via headless Edge.

Pipeline: Markdown -> HTML (tables, fenced code, toc, sane lists) -> headless
Edge --print-to-pdf. Output PDFs land in C:\\Users\\PICOS\\Downloads\\doc, one
per source .md, mirroring the docs/ folder names.
"""
import subprocess
import sys
import tempfile
import urllib.parse
from pathlib import Path

import markdown

DOCS_DIR = Path(r"d:\chehab\docs")
OUT_DIR = Path(r"C:\Users\PICOS\Downloads\doc")
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

# Extra Markdown files outside docs/ to also publish as PDFs, with the output
# stem to use. Lets us ship the web testing guide and the latest test results
# alongside the subsystem docs.
EXTRA_FILES = {
    Path(r"d:\chehab\web\TESTING.md"): "web-testing-guide",
    Path(r"d:\chehab\web\server\tests\TEST_REPORT.md"): "web-test-results",
}

CSS = """
@page { size: A4; margin: 16mm 14mm; }
* { box-sizing: border-box; }
body {
  font-family: -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  font-size: 10.5pt; line-height: 1.5; color: #1b1f24; max-width: 100%;
  margin: 0; padding: 0;
}
h1 { font-size: 20pt; border-bottom: 2px solid #d0d7de; padding-bottom: 6px; }
h2 { font-size: 15pt; border-bottom: 1px solid #d8dee4; padding-bottom: 4px;
     margin-top: 26px; }
h3 { font-size: 12.5pt; margin-top: 20px; }
h4 { font-size: 11pt; }
h1, h2, h3, h4 { page-break-after: avoid; }
p, li { orphans: 2; widows: 2; }
a { color: #0969da; text-decoration: none; }
code { font-family: "Cascadia Code", "Consolas", monospace; font-size: 9pt;
       background: #eff1f3; padding: 1px 4px; border-radius: 4px; }
pre { background: #f6f8fa; border: 1px solid #d0d7de; border-radius: 6px;
      padding: 10px 12px; overflow-x: auto; page-break-inside: avoid; }
pre code { background: none; padding: 0; font-size: 8pt; line-height: 1.35;
           white-space: pre; }
table { border-collapse: collapse; width: 100%; margin: 12px 0; font-size: 9pt;
        page-break-inside: avoid; }
th, td { border: 1px solid #d0d7de; padding: 5px 8px; text-align: left;
         vertical-align: top; }
th { background: #f1f3f5; }
tr:nth-child(even) td { background: #fbfcfd; }
blockquote { border-left: 4px solid #d0d7de; margin: 12px 0; padding: 2px 14px;
             color: #57606a; background: #f6f8fa; }
hr { border: none; border-top: 1px solid #d8dee4; margin: 20px 0; }
"""

HTML = """<!doctype html><html><head><meta charset="utf-8">
<style>{css}</style></head><body>{body}</body></html>"""


def convert(md_path: Path, out_stem: str | None = None) -> Path:
    text = md_path.read_text(encoding="utf-8")
    body = markdown.markdown(
        text,
        extensions=["tables", "fenced_code", "toc", "sane_lists", "attr_list"],
    )
    html = HTML.format(css=CSS, body=body)
    tmp = Path(tempfile.gettempdir()) / f"_md2pdf_{md_path.stem}.html"
    tmp.write_text(html, encoding="utf-8")

    out_pdf = OUT_DIR / f"{out_stem or md_path.stem}.pdf"
    file_url = "file:///" + urllib.parse.quote(str(tmp).replace("\\", "/"))
    subprocess.run(
        [EDGE, "--headless", "--disable-gpu", "--no-pdf-header-footer",
         f"--print-to-pdf={out_pdf}", file_url],
        check=True, timeout=120,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    return out_pdf


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    targets = sorted(DOCS_DIR.glob("*.md"))
    if len(sys.argv) > 1:
        wanted = set(sys.argv[1:])
        targets = [t for t in targets if t.stem in wanted or t.name in wanted]
    for md in targets:
        pdf = convert(md)
        size = pdf.stat().st_size if pdf.exists() else 0
        print(f"  {md.name:32s} -> {pdf.name:32s} ({size:>7,} bytes)")

    # Extra files outside docs/ (only when running the full set, no CLI filter).
    if len(sys.argv) <= 1:
        for src, stem in EXTRA_FILES.items():
            if not src.exists():
                print(f"  [skip] {src} (missing)")
                continue
            pdf = convert(src, out_stem=stem)
            size = pdf.stat().st_size if pdf.exists() else 0
            print(f"  {src.name:32s} -> {pdf.name:32s} ({size:>7,} bytes)")


if __name__ == "__main__":
    main()

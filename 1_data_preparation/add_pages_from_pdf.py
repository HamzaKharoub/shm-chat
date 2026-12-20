#!/usr/bin/env python3
"""
add_pages_from_pdf.py -- read each heading's page number from the PDF that Word made, and check
the heading numbers against the numbers printed in that PDF.

  python add_pages_from_pdf.py --md md_out --pdf <folder with the PDFs> [--fix-numbers]

For every .md file the PDF with the same name is searched. The table of contents lines (dot leaders,
or a page number at the end of the line) are skipped. For each heading, in order, the first matching
line is found: "<number> <title>". Then
  * the page comment under the heading is replaced by the real page,
  * if the PDF shows a different number than the .md (computed from Word's numbering), the heading is
    reported as number_differs; with --fix-numbers the .md heading is rewritten to the PDF's number.
Results: pdf_check_summary.csv and pdf_check_log.csv in the md folder.
"""
import argparse, csv, difflib, re, sys
from pathlib import Path
from pypdf import PdfReader

try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass

HEADING_RE = re.compile(r"^(#{2,4})\s+(\d+(?:\.\d+){0,3})\s+(.+?)\s*$")
PAGE_RE = re.compile(r"^<!--\s*page:\s*(\d+)\s*-->\s*$")
LINE_RE = re.compile(r"^\s*(\d+(?:\.\d+)*)\.?\s+(.+?)\s*$")
def norm(t):
    t = re.sub(r"==|\*\*|\[BILLEDE[^\]]*\]", "", t)
    return re.sub(r"\s+", " ", t.replace("\u00a0", " ")).lower().strip(" .:")

def key(t):
    """letters and digits only, so hyphens, slashes and spacing do not matter"""
    return re.sub(r"[\W_]+", "", norm(t))

def toc_like(line):
    return bool(re.search(r"\.{4,}", line)) or bool(re.search(r"\s\d{1,3}$", line) and LINE_RE.match(line))

def pdf_lines(pdf):
    out = []
    for i, page in enumerate(PdfReader(str(pdf)).pages, 1):
        for raw in (page.extract_text() or "").splitlines():
            line = raw.strip()
            if line and not toc_like(line):
                m = LINE_RE.match(line)
                if m: out.append((i, m.group(1), key(m.group(2))))
    return out

def find_pdf(pdf_dir, stem):
    for cand in (pdf_dir / f"{stem}.pdf",):
        if cand.exists(): return cand
    base = stem.lower()
    for p in pdf_dir.glob("*.pdf"):
        if re.sub(r"\s\(\d+\)$", "", p.stem).lower() == base: return p
    return None

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--md", required=True); ap.add_argument("--pdf", required=True)
    ap.add_argument("--fix-numbers", action="store_true")
    a = ap.parse_args()
    md_dir, pdf_dir = Path(a.md), Path(a.pdf)
    summary, log = [], []
    for md in sorted(md_dir.glob("*.md")):
        pdf = find_pdf(pdf_dir, md.stem)
        if pdf is None:
            summary.append([md.stem, "", "", "", "", "no PDF found"]); continue
        lines = pdf_lines(pdf)
        text = md.read_text(encoding="utf-8").split("\n")
        pos, found, differs, missing, heads = 0, 0, 0, 0, 0
        i = 0
        while i < len(text):
            m = HEADING_RE.match(text[i])
            if not m: i += 1; continue
            heads += 1
            hashes, num, title = m.group(1), m.group(2), key(m.group(3))
            hit = None
            for j in range(pos, len(lines)):
                pg, pnum, ptitle = lines[j]
                if title == ptitle or (title.startswith(ptitle) and len(ptitle) >= 12):
                    if len(title) >= 4 or pnum == num or j - pos < 40:   # short titles need the same number or to be close
                        hit = j; break
            if hit is None:
                missing += 1
                near = difflib.get_close_matches(title, [l[2] for l in lines[pos:pos + 60]], n=1, cutoff=0.5)
                log.append([md.stem, "heading_not_found_in_pdf", f"{num} {m.group(3)}"[:80] + (f"  | closest PDF line: {near[0]}" if near else "")])
            else:
                pg, pnum, _ = lines[hit]; pos = hit + 1; found += 1
                if pnum != num:
                    differs += 1; log.append([md.stem, "number_differs", f"md={num} pdf={pnum} {m.group(3)[:60]}"])
                    if a.fix_numbers: text[i] = f"{hashes} {pnum} {m.group(3)}"
                if i + 1 < len(text) and PAGE_RE.match(text[i + 1]): text[i + 1] = f"<!-- page: {pg} -->"
                else: text.insert(i + 1, f"<!-- page: {pg} -->")
            i += 1
        md.write_text("\n".join(text), encoding="utf-8")
        summary.append([md.stem, heads, found, differs, missing, "ok"])
    with open(md_dir / "pdf_check_summary.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f); wr.writerow(["file", "headings", "found_in_pdf", "number_differs", "not_found", "status"]); wr.writerows(summary)
    with open(md_dir / "pdf_check_log.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f); wr.writerow(["file", "event", "detail"]); wr.writerows(log)
    done = [s for s in summary if s[5] == "ok"]
    print(f"Checked {len(done)} files ({len(summary) - len(done)} without a PDF)")
    print(f"  headings: {sum(s[1] for s in done)}   found in PDF: {sum(s[2] for s in done)}   "
          f"number differs: {sum(s[3] for s in done)}   not found: {sum(s[4] for s in done)}")
    print("  details: pdf_check_summary.csv, pdf_check_log.csv")

if __name__ == "__main__":
    main()

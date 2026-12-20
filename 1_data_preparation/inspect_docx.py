#!/usr/bin/env python3
"""
inspect_docx.py -- report how the SPP Word files are built. Prints COUNTS ONLY
(no document text) unless --show-struck / --show-highlight is given, which
prints text to your own screen only.

  python inspect_docx.py --input <folder with .docx> [--output report.csv]

Reports per file and for the whole folder:
  * paragraph styles used (and which look like headings)
  * whether headings are auto-numbered (numPr via style or directly)
  * list types in use: bullet / decimal / lowerLetter / lowerRoman / ... and max depth
  * struck-through runs (and paragraphs whose paragraph mark is struck)
  * highlighted runs (colours) and shaded runs
  * tracked changes (w:ins / w:del) and words inside deletions
  * tables, images, text boxes (text boxes are NOT reachable by normal paragraph loops)
"""
import argparse, csv, re, zipfile
from collections import Counter
from pathlib import Path
from lxml import etree

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
NS = {"w": W}
def q(tag): return f"{{{W}}}{tag}"

def on(el):
    """True if a toggle property element (w:strike etc.) is present and not switched off."""
    if el is None: return False
    v = el.get(q("val"))
    return v not in ("0", "false", "off")

def load(zf, name):
    try: return etree.fromstring(zf.read(name))
    except KeyError: return None

def style_maps(styles):
    names, strike_styles, num_styles = {}, set(), {}
    if styles is None: return names, strike_styles, num_styles
    for st in styles.findall("w:style", NS):
        sid = st.get(q("styleId"))
        nm = st.find("w:name", NS)
        names[sid] = nm.get(q("val")) if nm is not None else sid
        rpr = st.find("w:rPr", NS)
        if rpr is not None and (on(rpr.find("w:strike", NS)) or on(rpr.find("w:dstrike", NS))):
            strike_styles.add(sid)
        numpr = st.find("w:pPr/w:numPr", NS)
        if numpr is not None:
            nid = numpr.find("w:numId", NS); lvl = numpr.find("w:ilvl", NS)
            num_styles[sid] = (nid.get(q("val")) if nid is not None else None,
                               int(lvl.get(q("val"))) if lvl is not None else 0)
    return names, strike_styles, num_styles

def numbering_maps(numbering):
    """(numId, ilvl) -> numFmt"""
    fmt = {}
    if numbering is None: return fmt
    abstract = {}
    for an in numbering.findall("w:abstractNum", NS):
        aid = an.get(q("abstractNumId"))
        for lvl in an.findall("w:lvl", NS):
            f = lvl.find("w:numFmt", NS)
            abstract[(aid, int(lvl.get(q("ilvl"))))] = f.get(q("val")) if f is not None else "?"
    for n in numbering.findall("w:num", NS):
        nid = n.get(q("numId")); a = n.find("w:abstractNumId", NS)
        if a is None: continue
        for (aid, il), f in abstract.items():
            if aid == a.get(q("val")):
                fmt[(nid, il)] = f
    return fmt

def words(el):
    txt = "".join(t.text or "" for t in el.iter(q("t"), q("delText")))
    return len(txt.split()), txt

def inspect(path, show_struck, show_hl):
    zf = zipfile.ZipFile(path)
    doc = load(zf, "word/document.xml")
    names, strike_styles, num_styles = style_maps(load(zf, "word/styles.xml"))
    fmt = numbering_maps(load(zf, "word/numbering.xml"))
    body = doc.find("w:body", NS)
    r = Counter(); styles = Counter(); listfmt = Counter(); hl = Counter()
    heading_numbered = Counter(); max_depth = 0
    struck_txt, hl_txt = [], []
    for p in body.iter(q("p")):
        r["paragraphs"] += 1
        ppr = p.find("w:pPr", NS)
        sid = None
        if ppr is not None and ppr.find("w:pStyle", NS) is not None:
            sid = ppr.find("w:pStyle", NS).get(q("val"))
        sname = names.get(sid, sid or "(default)")
        styles[sname] += 1
        # list / numbering
        nid, lvl = None, 0
        numpr = ppr.find("w:numPr", NS) if ppr is not None else None
        if numpr is not None:
            n = numpr.find("w:numId", NS); l = numpr.find("w:ilvl", NS)
            nid = n.get(q("val")) if n is not None else None
            lvl = int(l.get(q("val"))) if l is not None else 0
        elif sid in num_styles:
            nid, lvl = num_styles[sid]
        is_heading = bool(re.search(r"heading|overskrift", sname, re.I))
        if nid not in (None, "0"):
            f = fmt.get((nid, lvl), "?")
            if is_heading:
                heading_numbered[f] += 1
            else:
                listfmt[f] += 1; r["list_paragraphs"] += 1
                max_depth = max(max_depth, lvl + 1)
        elif is_heading:
            heading_numbered["(not auto-numbered)"] += 1
        # struck paragraph mark
        prpr = ppr.find("w:rPr", NS) if ppr is not None else None
        if prpr is not None and (on(prpr.find("w:strike", NS)) or on(prpr.find("w:dstrike", NS))):
            r["struck_paragraph_marks"] += 1
    for run in body.iter(q("r")):
        rpr = run.find("w:rPr", NS)
        nw, txt = words(run)
        if rpr is None or not txt.strip(): continue
        rs = rpr.find("w:rStyle", NS)
        struck = (on(rpr.find("w:strike", NS)) or on(rpr.find("w:dstrike", NS))
                  or (rs is not None and rs.get(q("val")) in strike_styles))
        if struck:
            r["struck_runs"] += 1; r["struck_words"] += nw; struck_txt.append(txt)
        h = rpr.find("w:highlight", NS)
        if h is not None and h.get(q("val")) != "none":
            hl[h.get(q("val"))] += 1; r["highlight_words"] += nw; hl_txt.append(txt)
        shd = rpr.find("w:shd", NS)
        if shd is not None and (shd.get(q("fill")) or "auto").lower() not in ("auto", "ffffff"):
            hl["shd:" + shd.get(q("fill"))] += 1
    r["tracked_ins"] = len(list(body.iter(q("ins"))))
    r["tracked_del"] = len(list(body.iter(q("del"))))
    r["words_in_deletions"] = sum(words(d)[0] for d in body.iter(q("del")))
    r["tables"] = len(list(body.iter(q("tbl"))))
    r["images"] = len(list(body.iter(q("drawing")))) + len(list(body.iter(q("pict"))))
    r["textboxes"] = len(list(body.iter(q("txbxContent"))))
    out = {"file": Path(path).name, **r, "max_list_depth": max_depth,
           "list_types": dict(listfmt), "heading_numbering": dict(heading_numbered),
           "highlight": dict(hl), "styles": dict(styles)}
    if show_struck and struck_txt:
        print(f"\n[{Path(path).name}] struck-through text:")
        for t in struck_txt: print("   -", t.strip()[:160])
    if show_hl and hl_txt:
        print(f"\n[{Path(path).name}] highlighted text:")
        for t in hl_txt: print("   -", t.strip()[:160])
    return out

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", default="docx_inspection.csv")
    ap.add_argument("--show-struck", action="store_true")
    ap.add_argument("--show-highlight", action="store_true")
    a = ap.parse_args()
    files = sorted(p for p in Path(a.input).rglob("*.docx") if not p.name.startswith("~$"))
    rows = []
    for f in files:
        try: rows.append(inspect(f, a.show_struck, a.show_highlight))
        except Exception as e: print(f"[skip] {f.name}: {e}")
    keys = ["file", "paragraphs", "list_paragraphs", "max_list_depth", "struck_runs", "struck_words",
            "struck_paragraph_marks", "highlight_words", "tracked_ins", "tracked_del",
            "words_in_deletions", "tables", "images", "textboxes"]
    with open(a.output, "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh); wr.writerow(keys + ["list_types", "heading_numbering", "highlight"])
        for x in rows: wr.writerow([x.get(k, 0) for k in keys] + [x["list_types"], x["heading_numbering"], x["highlight"]])
    n = len(rows)
    def docs(k): return sum(1 for x in rows if x.get(k, 0) > 0)
    print(f"\nFiles inspected: {n}   (details per file in {a.output})")
    for label, k in [("with struck-through text", "struck_runs"), ("with struck paragraph marks", "struck_paragraph_marks"),
                     ("with highlighted text", "highlight_words"), ("with tracked insertions", "tracked_ins"),
                     ("with tracked deletions", "tracked_del"), ("with tables", "tables"),
                     ("with images", "images"), ("with text boxes", "textboxes"), ("with list paragraphs", "list_paragraphs")]:
        print(f"  {docs(k):4d} files {label}")
    for title, key in [("List types", "list_types"), ("Heading numbering", "heading_numbering"), ("Highlight colours", "highlight")]:
        c = Counter()
        for x in rows: c.update(x[key])
        print(f"{title}: {dict(c)}")
    c = Counter()
    for x in rows: c.update(x["styles"])
    print("Most used paragraph styles:", c.most_common(15))
    print("Max list depth seen:", max((x["max_list_depth"] for x in rows), default=0))

if __name__ == "__main__":
    main()
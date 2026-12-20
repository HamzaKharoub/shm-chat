#!/usr/bin/env python3
"""
docx_to_markdown.py -- convert the SPP Word files to structured Markdown.

  python docx_to_markdown.py --input <folder with .docx> --output <folder for .md>

Reads the Word XML directly (needs only lxml). Compared with the PDF route it
  * keeps paragraph breaks, soft line breaks and nested lists with their real
    labels (-, 1., a), (i) ...),
  * drops struck-through text and logs every drop,
  * keeps highlighted text and marks it as ==text==  (highlights carry caveats),
  * reads text boxes, marks images as [BILLEDE: ...], keeps tables as tables,
  * skips the table of contents and headers/footers (no stray file names),
  * computes heading numbers (6, 6.1, 6.3.2) from Word's numbering and checks
    them against the document's own table of contents,
  * takes page numbers from the table of contents (fallback: Word's stored page breaks).

Outputs: <output>/<name>.md, <output>/extraction_summary.csv, <output>/extraction_log.csv
The log contains short text snippets of dropped content: keep it local.
"""
import argparse, csv, re, zipfile
from collections import defaultdict
from pathlib import Path
from lxml import etree

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
MC = "http://schemas.openxmlformats.org/markup-compatibility/2006"
R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
def w(t): return f"{{{W}}}{t}"
def ln(el): return etree.QName(el).localname if isinstance(el.tag, str) else ""
NS = {"w": W}

def on(el):
    if el is None: return False
    return el.get(w("val")) not in ("0", "false", "off")

# ---------------------------------------------------------------- numbering
def letters(n, upper=False):
    s = chr(ord("a") + (n - 1) % 26) * ((n - 1) // 26 + 1)
    return s.upper() if upper else s

def roman(n):
    out = ""
    for v, s in [(1000,"m"),(900,"cm"),(500,"d"),(400,"cd"),(100,"c"),(90,"xc"),
                 (50,"l"),(40,"xl"),(10,"x"),(9,"ix"),(5,"v"),(4,"iv"),(1,"i")]:
        while n >= v: out += s; n -= v
    return out

def fmt_num(n, f):
    return {"decimal": str(n), "decimalZero": f"{n:02d}",
            "lowerLetter": letters(n), "upperLetter": letters(n, True),
            "lowerRoman": roman(n), "upperRoman": roman(n).upper()}.get(f, str(n))

class Numbering:
    def __init__(self, root):
        self.abs, self.num_abs, self.override = {}, {}, defaultdict(dict)
        self.style_lvl, self.counters, self.seen = {}, {}, set()
        if root is None: return
        for an in root.findall("w:abstractNum", NS):
            aid = an.get(w("abstractNumId")); lv = {}
            for l in an.findall("w:lvl", NS):
                il = int(l.get(w("ilvl")))
                g = lambda t, a="val": (l.find(f"w:{t}", NS).get(w(a)) if l.find(f"w:{t}", NS) is not None else None)
                lv[il] = {"fmt": g("numFmt") or "decimal", "text": g("lvlText") or "", "start": int(g("start") or 1)}
                if g("pStyle"): self.style_lvl[(aid, g("pStyle"))] = il
            self.abs[aid] = lv
        for n in root.findall("w:num", NS):
            nid = n.get(w("numId")); a = n.find("w:abstractNumId", NS)
            if a is None: continue
            self.num_abs[nid] = a.get(w("val"))
            for o in n.findall("w:lvlOverride", NS):
                s = o.find("w:startOverride", NS)
                if s is not None: self.override[nid][int(o.get(w("ilvl")))] = int(s.get(w("val")))

    def ilvl_for_style(self, nid, sid):
        return self.style_lvl.get((self.num_abs.get(nid), sid))

    def label(self, nid, il):
        """Advance the counter for this list item and return (fmt, label text)."""
        aid = self.num_abs.get(nid)
        if aid is None or il not in self.abs.get(aid, {}): return None, None
        c = self.counters.setdefault(aid, {})
        lv = self.abs[aid]
        ov = self.override.get(nid, {})
        # A restart override applies when this list instance is first used AT that level; the parent
        # levels keep the running count of the shared list (checked against Word's own PDFs).
        if (nid, il) not in self.seen:
            self.seen.add((nid, il))
            if il in ov: c[il] = ov[il] - 1
        if lv[il]["fmt"] == "bullet":
            for d in [k for k in c if k > il]: c.pop(d)
            return "bullet", "-"
        c[il] = c.get(il, lv[il]["start"] - 1) + 1
        for k in range(il):                      # Word treats a skipped parent level as already started
            if k not in c and k in lv and lv[k]["fmt"] != "bullet": c[k] = ov.get(k, lv[k]["start"])
        for d in [k for k in c if k > il]: c.pop(d)
        def rep(m):
            k = int(m.group(1)) - 1
            val = c.get(k, ov.get(k, lv.get(k, {"start": 1})["start"]))
            return fmt_num(val, lv.get(k, {"fmt": "decimal"})["fmt"])
        return lv[il]["fmt"], re.sub(r"%(\d)", rep, lv[il]["text"])

# ---------------------------------------------------------------- styles
def load(zf, name):
    try: return etree.fromstring(zf.read(name))
    except KeyError: return None

def read_styles(root):
    names, strike, num = {}, set(), {}
    if root is None: return names, strike, num
    for st in root.findall("w:style", NS):
        sid = st.get(w("styleId")); nm = st.find("w:name", NS)
        names[sid] = nm.get(w("val")) if nm is not None else sid
        rpr = st.find("w:rPr", NS)
        if rpr is not None and (on(rpr.find("w:strike", NS)) or on(rpr.find("w:dstrike", NS))): strike.add(sid)
        np_ = st.find("w:pPr/w:numPr", NS)
        if np_ is not None:
            n = np_.find("w:numId", NS); l = np_.find("w:ilvl", NS)
            num[sid] = (n.get(w("val")) if n is not None else None, int(l.get(w("val"))) if l is not None else None)
    return names, strike, num

# ---------------------------------------------------------------- converter
class Converter:
    def __init__(self, path):
        zf = zipfile.ZipFile(path)
        self.doc = load(zf, "word/document.xml")
        self.names, self.strike_styles, self.style_num = read_styles(load(zf, "word/styles.xml"))
        self.num = Numbering(load(zf, "word/numbering.xml"))
        rels = load(zf, "word/_rels/document.xml.rels"); self.rels = {}
        if rels is not None:
            for r in rels: self.rels[r.get("Id")] = Path(r.get("Target", "")).name
        self.blocks, self.toc, self.log = [], [], []
        self.page = 1
        self.stats = defaultdict(int)

    # --- runs ---
    def run_parts(self, r):
        """-> list of ('text', str, hl, struck) | ('img', name) | ('box', [paragraph texts])"""
        rpr = r.find("w:rPr", NS); hl = struck = False
        if rpr is not None:
            h = rpr.find("w:highlight", NS); s = rpr.find("w:shd", NS); rs = rpr.find("w:rStyle", NS)
            hl = (h is not None and h.get(w("val")) != "none") or \
                 (s is not None and (s.get(w("fill")) or "auto").lower() not in ("auto", "ffffff"))
            struck = on(rpr.find("w:strike", NS)) or on(rpr.find("w:dstrike", NS)) or \
                     (rs is not None and rs.get(w("val")) in self.strike_styles)
        out = []
        def walk(el):
            for ch in el:
                t = ln(ch)
                if t == "t": out.append(("text", ch.text or "", hl, struck))
                elif t == "tab": out.append(("text", " ", hl, struck))
                elif t == "noBreakHyphen": out.append(("text", "-", hl, struck))
                elif t == "br":
                    if ch.get(w("type")) in ("page", "column"): self.page += 1
                    else: out.append(("text", "\n", hl, struck))
                elif t == "lastRenderedPageBreak": self.page += 1
                elif t == "AlternateContent":
                    c = ch.find(f"{{{MC}}}Choice")
                    if c is not None: walk(c)
                elif t in ("drawing", "pict"):
                    box = [x for x in ch.iter(w("txbxContent"))]
                    if box:
                        out.append(("box", [self.para_text(p) for p in box[0].iter(w("p"))]))
                    for b in ch.iter():
                        if ln(b) == "blip":
                            out.append(("img", self.rels.get(b.get(f"{{{R}}}embed"), "image")))
                        elif ln(b) == "imagedata":
                            out.append(("img", self.rels.get(b.get(f"{{{R}}}id"), "image")))
                elif t in ("sdt", "sdtContent"): walk(ch)
        walk(r)
        return out

    def parts(self, p):
        res = []
        def walk(el):
            for ch in el:
                t = ln(ch)
                if t == "r": res.extend(self.run_parts(ch))
                elif t in ("hyperlink", "ins", "smartTag", "fldSimple", "customXml", "sdt", "sdtContent"): walk(ch)
        walk(p)
        return res

    def para_text(self, p, drop_log=None, parts=None):
        """Text of a paragraph without struck text; highlighted text wrapped in ==..==."""
        pieces = []
        for part in (parts if parts is not None else self.parts(p)):
            if part[0] != "text": continue
            _, txt, hl, struck = part
            if struck:
                if drop_log is not None: drop_log.append(txt)
                continue
            if pieces and pieces[-1][1] == hl: pieces[-1][0] += txt
            else: pieces.append([txt, hl])
        out = ""
        for txt, hl in pieces:
            if hl and txt.strip():
                lead = txt[:len(txt) - len(txt.lstrip())]; trail = txt[len(txt.rstrip()):]
                out += f"{lead}=={txt.strip()}=={trail}"; self.stats["highlighted"] += 1
            else: out += txt
        out = re.sub(r"[ \t]+", " ", out)
        out = re.sub(r" ?\n ?", "\n", out)
        return out.strip()

    # --- paragraphs ---
    def handle_paragraph(self, p):
        ppr = p.find("w:pPr", NS)
        sid = ppr.find("w:pStyle", NS).get(w("val")) if ppr is not None and ppr.find("w:pStyle", NS) is not None else None
        sname = self.names.get(sid, sid or "")
        low = sname.lower()
        raw_all = "".join(t.text or "" for t in p.iter(w("t")))
        if low.startswith("toc"):
            toc_parts = self.parts(p)   # tabs between title and page number become spaces
            if low != "toc heading":
                self.toc.append("".join(x[1] for x in toc_parts if x[0] == "text"))
            return
        parts = self.parts(p)          # advances the page counter exactly once
        page_here = self.page
        # struck paragraph mark => whole paragraph dropped
        mark = ppr.find("w:rPr", NS) if ppr is not None else None
        if mark is not None and (on(mark.find("w:strike", NS)) or on(mark.find("w:dstrike", NS))):
            self.log.append(("struck_paragraph_mark_dropped", raw_all[:100])); self.stats["struck_dropped"] += 1
            return
        dropped = []
        text = self.para_text(p, dropped, parts)
        if dropped and not text:
            self.log.append(("struck_paragraph_dropped", " ".join(dropped)[:100])); self.stats["struck_dropped"] += 1
            return
        if dropped:
            self.log.append(("struck_text_dropped_in_paragraph", " ".join(dropped)[:100])); self.stats["struck_dropped"] += 1
        extras = []
        for part in parts:
            if part[0] == "img": extras.append(("image", part[1])); self.stats["images"] += 1
            elif part[0] == "box":
                t = " ".join(x for x in part[1] if x)
                if t: extras.append(("textbox", t)); self.stats["textboxes"] += 1
        # numbering
        nid = il = None
        np_ = ppr.find("w:numPr", NS) if ppr is not None else None
        if np_ is not None:
            n = np_.find("w:numId", NS); l = np_.find("w:ilvl", NS)
            nid = n.get(w("val")) if n is not None else None
            il = int(l.get(w("val"))) if l is not None else None
        elif sid in self.style_num:
            nid, il = self.style_num[sid]
        m = re.match(r"^(?:heading|overskrift)\s*(\d)", low)
        if m:
            level = int(m.group(1))
            if nid not in (None, "0"):
                if il is None: il = self.num.ilvl_for_style(nid, sid)
                if il is None: il = level - 1
                _, lab = self.num.label(nid, il)
                number = (lab or "").rstrip(". ").strip()
            else:
                number = ""
            if not text: return
            if number:
                self.blocks.append({"type": "heading", "level": level, "number": number,
                                    "title": text.replace("\n", " "), "page_est": page_here})
            else:
                self.log.append(("unnumbered_heading", text[:100]))
                self.blocks.append({"type": "para", "text": f"**{text}**"})
            return
        if text:
            if nid not in (None, "0"):
                if il is None: il = 0
                fmt, lab = self.num.label(nid, il)
                if lab is not None:
                    self.blocks.append({"type": "list", "level": il, "label": "" if lab == "-" else lab, "text": text})
                    self.stats["list_items"] += 1
                else: self.blocks.append({"type": "para", "text": text})
            else: self.blocks.append({"type": "para", "text": text})
        for kind, val in extras: self.blocks.append({"type": kind, "text": val})

    # --- tables ---
    def handle_table(self, tbl):
        rows = []
        for tr in tbl.findall("w:tr", NS):
            cells = []
            for tc in tr.findall("w:tc", NS):
                cell_bits = []
                for cp in tc.findall("w:p", NS):
                    cparts = self.parts(cp)
                    cell_bits.append(self.para_text(cp, None, cparts))
                    for x in cparts:
                        if x[0] == "img":
                            cell_bits.append(f"[BILLEDE: {x[1]}]"); self.stats["images"] += 1
                txt = " ".join(t for t in cell_bits if t).replace("|", "\\|").replace("\n", " ")
                span = tc.find("w:tcPr/w:gridSpan", NS)
                cells.append(txt)
                if span is not None:
                    cells.extend([""] * (int(span.get(w("val"))) - 1))
            rows.append(cells)
        if rows:
            self.blocks.append({"type": "table", "rows": rows}); self.stats["tables"] += 1

    def walk_body(self, container):
        for ch in container:
            t = ln(ch)
            if t == "p": self.handle_paragraph(ch)
            elif t == "tbl": self.handle_table(ch)
            elif t == "sdt":
                c = ch.find("w:sdtContent", NS)
                if c is not None: self.walk_body(c)
            elif t == "customXml": self.walk_body(ch)

    def convert(self):
        self.walk_body(self.doc.find("w:body", NS))
        self.attach_pages()
        return render(self.blocks)

    def attach_pages(self):
        toc = {}
        for t in self.toc:
            s = re.sub(r"\s+", " ", t.replace("\t", " ")).strip()
            m = re.match(r"^(\d+(?:\.\d+)*)\.?\s+(.+?)[\s.\u2026]*\s(\d{1,3})$", s)
            if m: toc[m.group(1)] = (re.sub(r"\s+", " ", m.group(2)).lower(), int(m.group(3)))
        heads = [b for b in self.blocks if b["type"] == "heading"]
        self.stats["headings"] = len(heads); self.stats["toc_entries"] = len(toc)
        seen = set()
        norm = lambda t: re.sub(r"\s+", " ", t).lower().strip(" .")
        for b in heads:
            e = toc.get(b["number"])
            if e and norm(e[0]) == norm(b["title"]):
                b["page"] = e[1]; seen.add(b["number"])
                if e[1] != b["page_est"]: self.stats["page_toc_vs_est_differ"] += 1
            elif e:   # same number, different title: the table of contents is probably out of date
                b["page"] = b["page_est"]; seen.add(b["number"])
                self.log.append(("toc_title_differs", f"{b['number']} heading='{b['title'][:40]}' toc='{e[0][:40]}'"))
                self.stats["toc_title_differs"] += 1
            else:
                b["page"] = b["page_est"]
                self.log.append(("heading_not_in_toc", f"{b['number']} {b['title']}"[:100])); self.stats["toc_mismatches"] += 1
        for num, (title, _) in toc.items():
            if num not in seen:
                self.log.append(("toc_entry_without_heading", f"{num} {title}"[:100])); self.stats["toc_mismatches"] += 1

# ---------------------------------------------------------------- output
def render(blocks):
    lines, prev = [], None
    def gap():
        if lines and lines[-1] != "": lines.append("")
    for b in blocks:
        t = b["type"]
        if t == "list":
            if prev != "list": gap()
            ind = "  " * b["level"]
            first, *rest = b["text"].split("\n")
            lab = (b["label"] + " ") if b["label"] else ""
            lines.append(f"{ind}- {lab}{first}")
            for r_ in rest: lines.append(f"{ind}  {r_}")
        else:
            gap()
            if t == "heading":
                lines.append(f"{'#' * min(b['level'] + 1, 4)} {b['number']} {b['title']}")
                lines.append(f"<!-- page: {b['page']} -->")
            elif t == "para": lines.append(b["text"])
            elif t == "table":
                rows = b["rows"]; n = max(len(r) for r in rows)
                rows = [r + [""] * (n - len(r)) for r in rows]
                lines.append("| " + " | ".join(rows[0]) + " |")
                lines.append("| " + " | ".join(["---"] * n) + " |")
                for r in rows[1:]: lines.append("| " + " | ".join(r) + " |")
            elif t == "image": lines.append(f"[BILLEDE: {b['text']}]")
            elif t == "textbox": lines.append(f"> [tekstboks] {b['text']}")
        prev = t
    return "\n".join(lines).strip() + "\n"

_COPY = re.compile(r"^(?P<base>.+?)\s\((?P<n>\d+)\)$")
def strip_copy(name):
    m = _COPY.match(name.strip())
    return (m.group("base").rstrip(), int(m.group("n"))) if m else (name.strip(), 0)

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True); ap.add_argument("--output", required=True)
    a = ap.parse_args()
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    chosen = {}
    for p in sorted(Path(a.input).glob("*.docx")):
        if p.name.startswith("~$"): continue
        base, idx = strip_copy(p.stem)
        if base.lower() not in chosen or idx < chosen[base.lower()][0]: chosen[base.lower()] = (idx, p, base)
    summary, logrows = [], []
    for idx, p, base in sorted(chosen.values(), key=lambda x: x[2]):
        try:
            c = Converter(p); body = c.convert()
        except Exception as e:
            print(f"[skip] {p.name}: {e}"); continue
        doc_id, _, title = base.partition("_")
        if not title: doc_id, title = base, base
        fm = f"---\ndoc_id: {doc_id.strip()}\ntitle: {title.strip()}\nsource_docx: {p.name}\n---\n\n"
        (out / f"{base}.md").write_text(fm + body, encoding="utf-8")
        s = c.stats
        summary.append([base, s["headings"], s["toc_entries"], s["toc_mismatches"], s["page_toc_vs_est_differ"],
                        s["list_items"], s["struck_dropped"], s["highlighted"], s["textboxes"], s["images"], s["tables"], s["toc_title_differs"]])
        for ev, d in c.log: logrows.append([base, ev, d])
    with open(out / "extraction_summary.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["file", "headings", "toc_entries", "toc_mismatches", "page_toc_vs_estimate_differ",
                     "list_items", "struck_dropped", "highlighted_pieces", "textboxes", "images", "tables", "toc_title_differs"])
        wr.writerows(summary)
    with open(out / "extraction_log.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f); wr.writerow(["file", "event", "snippet"]); wr.writerows(logrows)
    n = len(summary)
    print(f"Converted {n} files -> {out}")
    print(f"  headings: {sum(r[1] for r in summary)}   TOC entries: {sum(r[2] for r in summary)}   "
          f"files with numbering mismatch: {sum(1 for r in summary if r[3] > 0)}   headings whose TOC title differs: {sum(r[11] for r in summary)}")
    print(f"  struck items dropped: {sum(r[6] for r in summary)}   highlighted pieces kept: {sum(r[7] for r in summary)}   "
          f"text boxes: {sum(r[8] for r in summary)}   images: {sum(r[9] for r in summary)}")
    print(f"  details: extraction_summary.csv, extraction_log.csv")

if __name__ == "__main__":
    main()

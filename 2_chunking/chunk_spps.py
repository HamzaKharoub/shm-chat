#!/usr/bin/env python3
"""
chunk_spps.py -- build chunks from the Markdown written by docx_to_markdown.py.

  python chunk_spps.py --input <md folder> --output <folder> --strategy both --max-words 200

Strategies
  heading : chunks follow the document structure. A section is cut into BLOCKS
            (paragraph, top-level list item with all its children, table). Blocks are
            packed into chunks of at most --max-words words. Rules that protect meaning:
              * a paragraph ending in ':' stays together with the block that follows it,
              * a block longer than the limit is split by lines, and every piece repeats the
                block's first line (the list lead-in) or the table header,
              * every chunk text starts with the heading path unless --no-prefix is given.
  fixed   : flat baseline. The text of a document is one word stream cut into windows of
            --max-words words (--overlap words). No structure, no heading path.

Size unit is WORDS (a proxy for tokens); calibrate against each embedder's tokenizer.
Every chunk records subsection_id (doc_id#number), start_page (from the contents page),
and flags has_highlight / has_table / has_image.
For 'fixed' chunks that span several sections, subsection_id is the section holding most of
the words and sections_overlapped lists all of them; the scoring rule belongs in the
evaluation protocol.
"""
import argparse, json, re
from collections import Counter
from pathlib import Path

HEADING_RE = re.compile(r"^(#{2,4})\s+(\d+(?:\.\d+){0,3})\s+(.+?)\s*$")
PAGE_RE = re.compile(r"^<!--\s*page:\s*(\d+)\s*-->\s*$")
FRONT_RE = re.compile(r"\A---\n(.*?)\n---\n", re.DOTALL)
STAMDATA_TITLES = {"spp stamdata", "spp data"}
FILENAME_RE = re.compile(r"[\w\-.]+\.(?:docx|pdf)\b", re.IGNORECASE)   # safety net for stray file names
ABBREV = {"ca", "bl.a", "evt", "osv", "dvs", "f.eks", "fx", "kl", "nr", "max", "min", "jf", "pga",
          "ift", "vha", "m.m", "o.l", "o.a", "inkl", "ekskl", "pr", "stk", "mm", "pkt", "mht", "ifm"}

def wc(s): return len(s.split())

def parse_front_matter(text):
    m = FRONT_RE.match(text); meta = {}
    if m:
        for line in m.group(1).splitlines():
            if ":" in line:
                k, v = line.split(":", 1); meta[k.strip()] = v.strip()
        text = text[m.end():]
    return meta, text

def parse_sections(body):
    sections, stack = [], []
    cur = {"number": "0", "title": "Preamble", "level": 0, "path": [], "lines": [], "page": None}
    for line in body.splitlines():
        m = HEADING_RE.match(line)
        if m:
            sections.append(cur)
            num, title = m.group(2), m.group(3).strip(); level = num.count(".") + 1
            while stack and stack[-1][0] >= level: stack.pop()
            stack.append((level, f"{num} {title}"))
            cur = {"number": num, "title": title, "level": level, "path": [s for _, s in stack], "lines": [], "page": None}
            continue
        pm = PAGE_RE.match(line)
        if pm and not cur["lines"]:
            cur["page"] = int(pm.group(1)); continue
        cur["lines"].append(FILENAME_RE.sub(" ", line).rstrip())
    sections.append(cur)
    for s in sections:
        s["blocks"] = to_blocks(s["lines"])
        s["text"] = " ".join(" ".join(s["lines"]).split())
    return sections

def is_stamdata(sec): return " ".join(sec["title"].lower().split()) in STAMDATA_TITLES

HEADER_CODE = False     # --header-code: put the document code in front of the heading path of every chunk
SKIP_TEMPLATE = False   # --skip-template: leave out the standard template sections 1-5 (Formaal ... Ansvarsomraade) from the heading chunks
TEMPLATE_TITLES = {"formål", "forudsætninger", "undtagelser", "gyldighedsområde", "ansvarsområde"}
KEEP_PREAMBLE = False   # text before the first heading (title line etc.) is not indexed unless --keep-preamble

# ---------------------------------------------------------------- blocks
def to_blocks(lines):
    blocks, cur, kind = [], [], None
    def flush():
        nonlocal cur, kind
        if cur: blocks.append({"kind": kind, "lines": cur})
        cur, kind = [], None
    for line in lines:
        if not line.strip(): flush(); continue
        if re.match(r"^- ", line): flush(); cur, kind = [line], "list"
        elif kind == "list" and (re.match(r"^\s+- ", line) or line.startswith("  ")): cur.append(line)
        elif line.startswith("|"):
            if kind != "table": flush(); kind = "table"
            cur.append(line)
        elif kind == "para": cur.append(line)
        else: flush(); cur, kind = [line], "para"
    flush()
    # a lead-in paragraph ending with ':' stays with what follows
    out, i = [], 0
    while i < len(blocks):
        b = blocks[i]
        if b["kind"] == "para" and b["lines"][-1].rstrip().endswith(":") and i + 1 < len(blocks):
            n = blocks[i + 1]
            out.append({"kind": n["kind"], "lines": b["lines"] + n["lines"], "lead": b["lines"]}); i += 2
        else: out.append(b); i += 1
    return out

def split_sentences(text):
    parts = re.split(r"(?<=[.!?])\s+", text); out = []
    for p in parts:
        if out:
            prev = out[-1]; words = prev.split()
            last = words[-1].rstrip(".!?").lower() if words else ""
            starts_new = p[0].isupper() or p[0].isdigit() or p[0] in "\"“”(„="
            if (prev.endswith(".") and last in ABBREV) or not starts_new:
                out[-1] = prev + " " + p; continue
        out.append(p)
    return [s for s in out if s.strip()]

def split_block(b, max_words):
    """Return a list of text pieces, each <= max_words where possible."""
    text = "\n".join(b["lines"])
    if wc(text) <= max_words: return [text]
    if b["kind"] == "table":
        head, rows = b["lines"][:2], b["lines"][2:]
        prefix = head
    elif b.get("lead"): prefix = b["lead"]; rows = b["lines"][len(b["lead"]):]
    elif b["kind"] == "list": prefix = b["lines"][:1]; rows = b["lines"][1:]
    else: prefix, rows = [], b["lines"]
    units = []
    for r in rows:
        if wc(r) > max_words:
            units.extend(split_sentences(r))
        else: units.append(r)
    pieces, cur = [], []
    base = wc("\n".join(prefix))
    for u in units:
        if cur and base + wc("\n".join(cur)) + wc(u) > max_words:
            pieces.append("\n".join(prefix + cur)); cur = []
        cur.append(u)
    if cur: pieces.append("\n".join(prefix + cur))
    return pieces or [text]

def flags(text):
    return {"has_highlight": "==" in text,
            "has_table": any(l.startswith("|") for l in text.splitlines()),
            "has_image": "[BILLEDE:" in text}

def code_header(doc_id):
    """Header line built from the document code, e.g. 'SPP-DK-OV87-GENEREL-07' -> 'SPP-DK-OV87-GENEREL-07 (OV 87 GENEREL)'.
    The part in brackets writes the equipment code the way an operator types it: letters and digits apart, no leading zeros
    (VG02 -> VG 2, KM07 -> KM 7). Parts that are not an upper-case code (version numbers, free text) are left out of the brackets. OV7X gives OV 7 X."""
    words = []
    for part in doc_id.split("-")[2:]:
        if not re.fullmatch(r"[A-ZÆØÅ0-9]+", part) or not re.search(r"[A-ZÆØÅ]", part): continue
        for run in re.findall(r"[A-ZÆØÅ]+|\d+", part):
            words.append(str(int(run)) if run.isdigit() else run)
    return f"{doc_id} ({' '.join(words)})" if words else doc_id

def base_record(meta, strategy):
    return {"doc_id": meta["doc_id"], "doc_title": meta["title"],
            "source": meta.get("source_docx", meta.get("source_pdf", "")), "strategy": strategy}

def chunks_heading(meta, sections, max_words, overlap, prefix):
    out = []
    for sec in sections:
        if is_stamdata(sec) or not sec["blocks"]: continue
        if sec["number"] == "0" and not KEEP_PREAMBLE: continue
        if SKIP_TEMPLATE and "." not in sec["number"] and " ".join(sec["title"].lower().split()) in TEMPLATE_TITLES: continue
        units = [p for b in sec["blocks"] for p in split_block(b, max_words)]
        groups, cur = [], []
        for u in units:
            if cur and sum(wc(x) for x in cur) + wc(u) > max_words:
                groups.append(cur); cur = cur[-overlap:] if overlap else []
            cur.append(u)
        if cur: groups.append(cur)
        path = " > ".join([meta["title"]] + sec["path"])
        for i, g in enumerate(groups, 1):
            body = "\n\n".join(g).replace("\n\n- ", "\n- ")
            head = f"{code_header(meta['doc_id'])} {path}" if HEADER_CODE else path
            text = f"{head}\n\n{body}" if prefix else body
            rec = base_record(meta, "heading")
            rec.update({"subsection_id": f"{meta['doc_id']}#{sec['number']}",
                        "sections_overlapped": [f"{meta['doc_id']}#{sec['number']}"],
                        "section_number": sec["number"], "section_title": sec["title"],
                        "heading_path": path, "part": i, "n_parts": len(groups),
                        "n_words": wc(body), "start_page": sec["page"], "text": text, **flags(body)})
            out.append(rec)
    return out

def merge_small(chunks, min_words, max_words):
    """Merge consecutive chunks of one document while the running chunk has fewer than min_words words
    (and the sum stays within max_words). The merged chunk keeps every section it covers in
    sections_overlapped; subsection_id and heading_path are those of its first section."""
    if not min_words: return chunks
    out, acc = [], None
    for c in chunks:
        if acc is None: acc = dict(c); continue
        can = acc["n_words"] < min_words and acc["n_words"] + c["n_words"] <= max_words and acc["part"] == acc["n_parts"]
        if can:
            acc["text"] = acc["text"] + "\n\n" + c["text"]; acc["n_words"] += c["n_words"]
            acc["sections_overlapped"] = list(dict.fromkeys(acc["sections_overlapped"] + c["sections_overlapped"]))
            acc["has_highlight"] = acc["has_highlight"] or c["has_highlight"]
            acc["has_table"] = acc["has_table"] or c["has_table"]; acc["has_image"] = acc["has_image"] or c["has_image"]
            acc["part"] = acc["n_parts"] = 1
        else:
            out.append(acc); acc = dict(c)
    if acc is not None: out.append(acc)
    return out

def chunks_fixed(meta, sections, max_words, overlap_words):
    stream = []
    for sec in sections:
        if is_stamdata(sec): continue
        if sec["number"] == "0" and not KEEP_PREAMBLE: continue
        key = f"{meta['doc_id']}#{sec['number']}"
        head = [] if sec["number"] == "0" else f"{sec['number']} {sec['title']}".split()
        flat = re.sub(r"[|=]", " ", sec["text"]).replace("- - -", " ")
        for wd in head + [t for t in flat.split() if t != "---"]:
            stream.append((wd, key, sec["page"]))
    out, n = [], len(stream); step = max(1, max_words - overlap_words); start = 0
    while start < n:
        end = min(start + max_words, n); win = stream[start:end]
        counts = Counter(k for _, k, _ in win)
        rec = base_record(meta, "fixed")
        rec.update({"subsection_id": counts.most_common(1)[0][0],
                    "sections_overlapped": list(dict.fromkeys(k for _, k, _ in win)),
                    "section_number": None, "section_title": None, "heading_path": None,
                    "part": len(out) + 1, "n_parts": None, "n_words": len(win),
                    "start_page": next((p for _, _, p in win if p), None),
                    "text": " ".join(x for x, _, _ in win), "has_highlight": False,
                    "has_table": False, "has_image": False})
        out.append(rec)
        if end == n: break
        start += step
    for r in out: r["n_parts"] = len(out)
    return out

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True); ap.add_argument("--output", required=True)
    ap.add_argument("--strategy", choices=["heading", "fixed", "both"], default="both")
    ap.add_argument("--max-words", type=int, default=200)
    ap.add_argument("--overlap", type=int, default=0, help="heading: overlapping blocks; fixed: overlapping words")
    ap.add_argument("--no-prefix", action="store_true")
    ap.add_argument("--min-words", type=int, default=0, help="heading: merge neighbouring chunks until they have at least this many words (0 = off)")
    ap.add_argument("--keep-preamble", action="store_true")
    ap.add_argument("--header-code", action="store_true", help="heading: start every chunk text with the document code and its operator spelling (OV87 -> OV 87)")
    ap.add_argument("--skip-template", action="store_true", help="heading: leave out the template sections Formaal, Forudsaetninger, Undtagelser, Gyldighedsomraade, Ansvarsomraade")
    a = ap.parse_args()
    global KEEP_PREAMBLE, SKIP_TEMPLATE, HEADER_CODE; KEEP_PREAMBLE = a.keep_preamble; SKIP_TEMPLATE = a.skip_template; HEADER_CODE = a.header_code
    out_dir = Path(a.output); out_dir.mkdir(parents=True, exist_ok=True)
    strategies = ["heading", "fixed"] if a.strategy == "both" else [a.strategy]
    results = {s: [] for s in strategies}; docs = []
    for md in sorted(Path(a.input).glob("*.md")):
        meta, body = parse_front_matter(md.read_text(encoding="utf-8"))
        meta.setdefault("doc_id", md.stem); meta.setdefault("title", md.stem)
        sections = parse_sections(body)
        docs.append({"doc_id": meta["doc_id"], "title": meta["title"], "n_sections": len(sections),
                     "stamdata": next((s["text"] for s in sections if is_stamdata(s)), "")})
        if "heading" in strategies: results["heading"] += merge_small(chunks_heading(meta, sections, a.max_words, a.overlap, not a.no_prefix), a.min_words, a.max_words)
        if "fixed" in strategies: results["fixed"] += chunks_fixed(meta, sections, a.max_words, a.overlap)
    with open(out_dir / "documents.jsonl", "w", encoding="utf-8") as f:
        for d in docs: f.write(json.dumps(d, ensure_ascii=False) + "\n")
    for s, chunks in results.items():
        suffix = ("_noprefix" if (s == "heading" and a.no_prefix) else "") + (f"_min{a.min_words}" if (s == "heading" and a.min_words) else "") + ("_notemplate" if (s == "heading" and a.skip_template) else "") + ("_code" if (s == "heading" and a.header_code) else "")
        path = out_dir / f"chunks_{s}_{a.max_words}w{suffix}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for i, c in enumerate(chunks, 1):
                c["chunk_id"] = f"{c['doc_id']}|{s}|{i:04d}"; f.write(json.dumps(c, ensure_ascii=False) + "\n")
        w = [c["n_words"] for c in chunks]
        print(f"{s:8s} docs={len(docs)} chunks={len(chunks)} words min/mean/max={min(w)}/{sum(w)/len(w):.0f}/{max(w)} -> {path.name}")

if __name__ == "__main__":
    main()

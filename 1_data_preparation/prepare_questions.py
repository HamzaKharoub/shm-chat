#!/usr/bin/env python3
"""
prepare_questions.py -- turn the labelled question sheet (CSV) into questions.jsonl, match each document
title to a document in the corpus, and assign dev/test.

  python prepare_questions.py --csv questions.csv --chunks chunks\\chunks_heading_200w.jsonl --out questions.jsonl
                              [--split-by document|question] [--every 3]

Columns used: 1 = question, 2 = correct subsection(s), 3 = correct document. The result columns of the
earlier group (Top K ...) are kept as reference only.
Split: every Nth item is dev, the rest test. --split-by document (default) puts all questions of one document
in the same set, so tuning on dev never touches a document that is tested. --split-by question splits rows.
Checks written to questions_check.csv: document match score, gold section missing from the document,
and gold sections that Excel may have shortened (6.1 where the document also has 6.10).
Gold rule used later: a retrieved chunk is a hit if one of its sections equals a gold section or lies
below it (gold "6" accepts 6.1, 6.2 ...). "Intet punkt-label" is scored at document level.
"""
import argparse, csv, difflib, json, re, sys
from collections import OrderedDict
from pathlib import Path

try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass

key = lambda t: re.sub(r"[\W_]+", "", (t or "").casefold())
NUM = re.compile(r"\d+(?:\.\d+)*")

def load_docs(chunks_path):
    docs = OrderedDict()
    for line in open(chunks_path, encoding="utf-8"):
        c = json.loads(line)
        d = docs.setdefault(c["doc_id"], {"title": c["doc_title"], "sections": set()})
        for s in c.get("sections_overlapped", []): d["sections"].add(s.split("#", 1)[1])
        d["sections"].add(c["section_number"])
    return docs

def match_doc(raw, docs):
    k = key(re.sub(r"^SPP-DK-", "", raw))
    code = key(re.sub(r"^SPP-DK-", "", raw.split("_", 1)[0])) if "_" in raw else ""
    best = []
    for did, d in docs.items():
        cands = [key(d["title"]), key(re.sub(r"^SPP-DK-", "", did)), key(did.split("_", 1)[-1])]
        sc = 0.0
        for c in cands:
            if not c or not k: continue
            if k == c: s = 1.0
            elif k in c or c in k:
                s = (0.85 + 0.14 * min(len(k), len(c)) / max(len(k), len(c))) if min(len(k), len(c)) >= 10 else 0.6
            else: s = difflib.SequenceMatcher(None, k, c).ratio()
            sc = max(sc, s)
        if code and len(code) >= 6 and code == key(re.sub(r"^SPP-DK-", "", did.split("_", 1)[0])): sc = 1.0   # the sheet gives the document code
        best.append((sc, did))
    best.sort(reverse=True)
    return best[0], (best[1] if len(best) > 1 else (0, "")), best[:3]

def parse_gold(raw):
    if "intet punkt" in raw.casefold(): return []
    return list(dict.fromkeys(NUM.findall(raw)))

def below(sec, gold): return sec == gold or sec.startswith(gold + ".")

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True); ap.add_argument("--chunks", required=True); ap.add_argument("--out", default="questions.jsonl")
    ap.add_argument("--overrides", help="CSV with columns id,doc_ids,gold; doc_ids (several separated by ;) fixes or widens the document match, gold replaces the gold sections. Every change is a label correction and goes into the report")
    ap.add_argument("--split-by", choices=["document", "question"], default="document"); ap.add_argument("--every", type=int, default=3)
    a = ap.parse_args()
    docs = load_docs(a.chunks)
    overrides, gold_fix = {}, {}
    if a.overrides:
        for r in csv.DictReader(open(a.overrides, encoding="utf-8-sig")):
            qi = r["id"].strip()
            if (r.get("doc_ids") or "").strip():
                overrides[qi] = [d.strip() for d in r["doc_ids"].split(";") if d.strip()]
                for d in overrides[qi]:
                    if d not in docs: sys.exit(f"override {qi}: {d} is not a document in {a.chunks}")
            if (r.get("gold") or "").strip(): gold_fix[qi] = r["gold"].strip()
    rows = []
    with open(a.csv, encoding="utf-8-sig", newline="") as f:
        rd = csv.reader(f); next(rd)
        for r in rd:
            if len(r) >= 3 and r[0].strip() and r[1].strip() and r[2].strip(): rows.append(r)
    qs = []
    for i, r in enumerate(rows, 1):
        (sc, did), (sc2, did2), top3 = match_doc(r[2].strip(), docs)
        qid = f"q{i:02d}"
        if qid in overrides:
            dids = overrides[qid]; did = dids[0]; sc = 1.0; sc2 = 0.0; top3 = []
        else:
            dids = [did]
        gold_raw = gold_fix.get(qid, r[1].strip())
        gold = parse_gold(gold_raw)
        secs = set().union(*[docs[d]["sections"] for d in dids])
        flags = []
        if sc < 0.9: flags.append("check_document_match")
        if sc - sc2 < 0.05: flags.append("document_match_ambiguous")
        for g in gold:
            if not any(below(s, g) for s in secs): flags.append(f"gold_{g}_not_in_document")
            if re.fullmatch(r"\d+\.\d", g) and (g + "0") in secs: flags.append(f"excel_may_have_shortened_{g}")
        qs.append({"id": f"q{i:02d}", "question": r[0].strip(), "gold_sections": gold, "gold_raw": gold_raw, "gold_raw_original": r[1].strip(),
                   "doc_id": did, "doc_ids": dids, "candidates": [f"{d} ({x:.2f})" for x, d in top3], "sections_in_doc": sorted(secs, key=lambda t: [int(n) for n in t.split(".")]), "doc_title_raw": r[2].strip(), "match_score": round(sc, 2), "level": "section" if gold else "document",
                   "reference_group4": [x.strip() for x in r[6:9]] if len(r) >= 9 else [], "flags": flags})
    # split
    if a.split_by == "question":
        for i, q in enumerate(qs, 1): q["split"] = "dev" if i % a.every == 0 else "test"
    else:
        order = list(OrderedDict.fromkeys(q["doc_id"] for q in qs))
        dev = {d for i, d in enumerate(order, 1) if i % a.every == 0}
        for q in qs: q["split"] = "dev" if q["doc_id"] in dev else "test"
    with open(a.out, "w", encoding="utf-8") as f:
        for q in qs: f.write(json.dumps(q, ensure_ascii=False) + "\n")
    with open("questions_check.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["id", "split", "document_in_sheet", "matched_doc_id", "score", "gold", "flags"])
        for q in qs: w.writerow([q["id"], q["split"], q["doc_title_raw"], q["doc_id"], q["match_score"], q["gold_raw"], " ".join(q["flags"])])
    nd = sum(q["split"] == "dev" for q in qs)
    print(f"{len(qs)} questions, {len(set(q['doc_id'] for q in qs))} documents; split by {a.split_by}: dev={nd} test={len(qs) - nd}")
    bad = [q for q in qs if q["flags"]]
    print(f"{len(bad)} questions need a look (details: questions_check.csv):")
    for q in bad:
        print(f"  {q['id']}  sheet: {q['doc_title_raw'][:60]!r}  gold: {q['gold_raw']}   {' '.join(q['flags'])}")
        for c in q["candidates"]: print(f"        candidate: {c}")
        if any("not_in_document" in f for f in q["flags"]): print(f"        sections found in {q['doc_id'][:40]}: {' '.join(q['sections_in_doc'])}")

if __name__ == "__main__":
    main()

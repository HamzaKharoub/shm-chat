#!/usr/bin/env python3
"""
grid_bm25.py -- try a small, fixed grid of BM25 settings on the DEV questions and print one table.

  python grid_bm25.py --questions questions.jsonl --chunks chunks\\chunks_heading_200w.jsonl chunks\\chunks_heading_200w_min40.jsonl ...
Grid: b in {0.3, 0.5, 0.75, 0.9}, k1 in {1.2, 2.0}, prefix in {0 (no stemming), 5}. Dev questions only (the test split
cannot be selected here). Means only, no confidence intervals: this is for choosing settings, not for reporting.
Writes grid_results.csv. With 12 dev questions, differences of one question (8 points) are noise: the rule is to keep
the defaults (k1 1.2, b 0.75, prefix 0) unless a setting is clearly and consistently better across chunk variants.
"""
import argparse, csv, itertools, json, sys
from pathlib import Path
import eval_retrieval as E

try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass

def run(chunks, qs, k1, b, prefix, rule):
    E.RULE = rule
    bm = E.BM25([E.tokenize(c["text"], prefix) for c in chunks], k1, b)
    res = {"R@1": 0, "R@5": 0, "R@10": 0, "R@20": 0, "MRR": 0.0, "docR@10": 0}
    for q in qs:
        sc = bm.scores(E.tokenize(q["question"], prefix))
        order = sorted(sc, key=lambda i: -sc[i])[:20]
        rel = [1 if E.is_hit(chunks[i], q) else 0 for i in order]
        drel = [1 if chunks[i]["doc_id"] in q["doc_ids"] else 0 for i in order]
        first = next((r + 1 for r, x in enumerate(rel) if x), None)
        for k in (1, 5, 10, 20): res[f"R@{k}"] += 1 if any(rel[:k]) else 0
        res["docR@10"] += 1 if any(drel[:10]) else 0
        res["MRR"] += 1 / first if first else 0
    return {k: v / len(qs) for k, v in res.items()}

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", required=True); ap.add_argument("--chunks", nargs="+", required=True)
    ap.add_argument("--rule", choices=["overlapped", "majority"], default="majority")
    a = ap.parse_args()
    qs = [q for q in map(json.loads, open(a.questions, encoding="utf-8")) if q["split"] == "dev"]
    rows = []
    for f in a.chunks:
        chunks = [json.loads(l) for l in open(f, encoding="utf-8")]
        for b, k1, pre in itertools.product((0.3, 0.5, 0.75, 0.9), (1.2, 2.0), (0, 5)):
            r = run(chunks, qs, k1, b, pre, a.rule)
            rows.append([Path(f).name.replace("chunks_", "").replace(".jsonl", ""), len(chunks), b, k1, pre] + [round(r[m], 3) for m in r])
    hdr = ["chunks", "n", "b", "k1", "prefix", "R@1", "R@5", "R@10", "R@20", "MRR", "docR@10"]
    with open("grid_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(hdr); w.writerows(rows)
    print(f"dev questions: {len(qs)}   rule for fixed chunks: {a.rule}   (defaults: b 0.75, k1 1.2, prefix 0)")
    print("%-34s %5s %5s %4s %6s %5s %5s %5s %5s %5s %7s" % tuple(hdr))
    for r in sorted(rows, key=lambda x: -x[9])[:25]:
        print("%-34s %5d %5.2f %4.1f %6d %5.2f %5.2f %5.2f %5.2f %5.2f %7.2f" % tuple(r))
    print("\nbest MRR per chunk variant, and the same variant with default settings:")
    for f in dict.fromkeys(r[0] for r in rows):
        sub = [r for r in rows if r[0] == f]
        best = max(sub, key=lambda x: x[9]); dflt = next(r for r in sub if (r[2], r[3], r[4]) == (0.75, 1.2, 0))
        print(f"  {f:34s} default MRR {dflt[9]:.2f} R@10 {dflt[7]:.2f} | best MRR {best[9]:.2f} (b={best[2]}, k1={best[3]}, prefix={best[4]}) R@10 {best[7]:.2f}")

if __name__ == "__main__":
    main()

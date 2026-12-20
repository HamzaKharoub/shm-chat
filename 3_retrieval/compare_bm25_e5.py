#!/usr/bin/env python3
"""
compare_bm25_e5.py -- where do BM25 and e5 disagree? DEV questions only (the test split cannot be selected here).

  python compare_bm25_e5.py --chunks chunks\\chunks_heading_200w_notemplate.jsonl --questions questions.jsonl --emb emb_e5large.npz

Uses the frozen BM25 settings (k1 2.0, b 0.5, cut at 5 letters), the same hit rule as eval_retrieval.py and the same
reciprocal rank fusion (k 60). For every dev question it prints the rank of the first correct chunk in BM25, e5 and the
hybrid (0 = no correct chunk in the whole list), and which method was better. Writes bm25_vs_e5_dev.csv.
Nothing is tuned and nothing is chosen from this: it only shows, per question, what each method did.
"""
import argparse, csv, json, sys
from collections import defaultdict
import numpy as np
import eval_retrieval as E

try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass

def first_rank(order, chunks, q):
    for r, i in enumerate(order, 1):
        if E.is_hit(chunks[i], q): return r
    return 0

def label(c): return f"{c['doc_id'].replace('SPP-DK-', '')[:22]} {c['section_number']}"

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chunks", required=True); ap.add_argument("--questions", required=True); ap.add_argument("--emb", required=True)
    ap.add_argument("--k1", type=float, default=2.0); ap.add_argument("--b", type=float, default=0.5); ap.add_argument("--prefix", type=int, default=5)
    ap.add_argument("--rrf-k", type=int, default=60); ap.add_argument("--rule", default="overlapped")
    a = ap.parse_args()
    E.RULE = a.rule
    chunks = [json.loads(l) for l in open(a.chunks, encoding="utf-8")]
    qs = [q for q in map(json.loads, open(a.questions, encoding="utf-8")) if q["split"] == "dev"]
    z = np.load(a.emb, allow_pickle=False)
    if list(z["chunk_ids"]) != [c["chunk_id"] for c in chunks]: sys.exit("The embeddings were made for a different chunk file.")
    qvec = {i: v for i, v in zip(z["q_ids"], z["q_emb"])}; emb = z["chunk_emb"]
    bm = E.BM25([E.tokenize(c["text"], a.prefix) for c in chunks], a.k1, a.b)
    rows = []
    for q in qs:
        sc = bm.scores(E.tokenize(q["question"], a.prefix))
        border = sorted(sc, key=lambda i: -sc[i])                 # only chunks that share a word get a score
        dorder = [int(i) for i in np.argsort(-(emb @ qvec[q["id"]]))]
        fused = defaultdict(float)
        for r, i in enumerate(border, 1): fused[i] += 1.0 / (a.rrf_k + r)
        for r, i in enumerate(dorder, 1): fused[i] += 1.0 / (a.rrf_k + r)
        horder = sorted(fused, key=lambda i: -fused[i])
        rb, rd, rh = first_rank(border, chunks, q), first_rank(dorder, chunks, q), first_rank(horder, chunks, q)
        key = lambda r: r if r else 10**6
        who = "same" if key(rb) == key(rd) else ("BM25 better" if key(rb) < key(rd) else "e5 better")
        rows.append([q["id"], q["question"], q["gold_raw"], rb, rd, rh, who, label(chunks[border[0]]) if border else "-", label(chunks[dorder[0]]), label(chunks[horder[0]])])
    hdr = ["id", "question", "gold", "BM25_rank", "e5_rank", "hybrid_rank", "better", "BM25_top1", "e5_top1", "hybrid_top1"]
    with open("bm25_vs_e5_dev.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(hdr); w.writerows(rows)
    print(f"{len(rows)} dev questions (rank of first correct chunk; 0 = none in the list)")
    print(f"{'id':5} {'BM25':>5} {'e5':>5} {'hybrid':>6}  better")
    for r in rows: print(f"{r[0]:5} {r[3]:>5} {r[4]:>5} {r[5]:>6}  {r[6]}")
    for w_ in ("BM25 better", "e5 better", "same"): print(w_, sum(r[6] == w_ for r in rows))
    for r in rows:
        if r[6] != "same":
            print(f"\n{r[0]}  {r[6]}: {r[1]}\n   gold {r[2]}\n   BM25 top1: {r[7]}\n   e5 top1:   {r[8]}")
if __name__ == "__main__":
    main()

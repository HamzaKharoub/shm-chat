#!/usr/bin/env python3
"""
time_retrieval.py -- time per question for each retrieval method (the figure for the response-time requirement PR-6).

  python time_retrieval.py --chunks chunks\\chunks_heading_200w_notemplate.jsonl --questions questions.jsonl ^
      --emb emb_e5large.npz --model intfloat/multilingual-e5-large --query-prefix "query: " ^
      [--rerank BAAI/bge-reranker-v2-m3 --rerank-top 30]

Measures, for every DEVELOPMENT question (labels are not used, only the question text), the time from the question to the
ranked list, one value per question and method:
  bm25    tokenising + BM25 scoring
  dense   encoding the question with the embedding model + dot product with all chunk vectors
  hybrid  bm25 + dense + reciprocal rank fusion (k=60)
  rerank  (optional) hybrid + cross-encoder re-ordering of the top results
Model loading and one warm-up question are NOT counted (they happen once when the system starts).
Every run appends one line per method to timing.csv. Requires eval_retrieval.py in the same folder.
"""
import argparse, csv, json, platform, statistics, sys, time
from collections import defaultdict
from pathlib import Path

try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass

from eval_retrieval import BM25, tokenize


def summary(ts):
    ts = sorted(ts)
    p95 = ts[min(len(ts) - 1, int(round(0.95 * (len(ts) - 1))))]
    return statistics.median(ts), statistics.mean(ts), p95, ts[-1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chunks", required=True); ap.add_argument("--questions", required=True)
    ap.add_argument("--emb", required=True, help="embeddings file made by embed_chunks.py (chunk vectors)")
    ap.add_argument("--model", default="intfloat/multilingual-e5-large"); ap.add_argument("--query-prefix", default="query: ")
    ap.add_argument("--k1", type=float, default=2.0); ap.add_argument("--b", type=float, default=0.5)
    ap.add_argument("--prefix", type=int, default=5); ap.add_argument("--rrf-k", type=int, default=60)
    ap.add_argument("--rerank", help="cross-encoder model, e.g. BAAI/bge-reranker-v2-m3")
    ap.add_argument("--rerank-top", type=int, default=30)
    ap.add_argument("--tag", default="timing")
    a = ap.parse_args()

    import numpy as np
    chunks = [json.loads(l) for l in open(a.chunks, encoding="utf-8")]
    qs = [json.loads(l) for l in open(a.questions, encoding="utf-8")]
    qs = [q for q in qs if q["split"] == "dev"]          # timing uses development questions only
    texts = [q["question"] for q in qs]

    bm = BM25([tokenize(c["text"], a.prefix) for c in chunks], a.k1, a.b)
    z = np.load(a.emb, allow_pickle=False)
    if list(z["chunk_ids"]) != [c["chunk_id"] for c in chunks]:
        sys.exit("The embeddings were made for a different chunk file. Use the chunk file the embeddings belong to.")
    emb = z["chunk_emb"]

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(a.model)
    reranker = None
    if a.rerank:
        from sentence_transformers import CrossEncoder
        reranker = CrossEncoder(a.rerank, max_length=512)

    def do_bm25(q):
        sc = bm.scores(tokenize(q, a.prefix))
        return sorted(sc, key=lambda i: -sc[i])[:20]

    def do_dense(q):
        v = model.encode([a.query_prefix + q], normalize_embeddings=True)[0]
        ds = emb @ v
        return [int(i) for i in np.argsort(-ds)][:20]

    def do_hybrid(q, pool=20):
        sc = bm.scores(tokenize(q, a.prefix))
        border = sorted(sc, key=lambda i: -sc[i])
        v = model.encode([a.query_prefix + q], normalize_embeddings=True)[0]
        dorder = [int(i) for i in np.argsort(-(emb @ v))]
        fused = defaultdict(float)
        for r, i in enumerate(border, 1): fused[i] += 1.0 / (a.rrf_k + r)
        for r, i in enumerate(dorder, 1): fused[i] += 1.0 / (a.rrf_k + r)
        return sorted(fused, key=lambda i: -fused[i])[:pool]

    def do_rerank(q):
        top = do_hybrid(q, pool=max(20, a.rerank_top))[:a.rerank_top]
        s = reranker.predict([(q, chunks[i]["text"]) for i in top], batch_size=4, show_progress_bar=False)
        return [i for _, i in sorted(zip(s, top), key=lambda t: -t[0])]

    methods = [("bm25", do_bm25), ("dense", do_dense), ("hybrid", do_hybrid)]
    if reranker: methods.append((f"hybrid+rerank@{a.rerank_top}", do_rerank))

    print(f"{len(qs)} development questions | {len(chunks)} chunks | {platform.processor()} | python {platform.python_version()}")
    print("warm-up (not counted)...", flush=True)
    for _, f in methods: f(texts[0])

    rows = []
    print(f"{'method':22s} {'median':>9s} {'mean':>9s} {'p95':>9s} {'slowest':>9s}   (seconds per question)")
    for name, f in methods:
        ts = []
        for t in texts:
            t0 = time.perf_counter(); f(t); ts.append(time.perf_counter() - t0)
        med, mean, p95, mx = summary(ts)
        print(f"{name:22s} {med:9.3f} {mean:9.3f} {p95:9.3f} {mx:9.3f}", flush=True)
        rows.append([time.strftime("%Y-%m-%d %H:%M:%S"), a.tag, name, len(ts), round(med, 4), round(mean, 4), round(p95, 4), round(mx, 4),
                     Path(a.chunks).name, a.model, a.rerank or "", platform.processor(), platform.python_version()])
    new = not Path("timing.csv").exists()
    with open("timing.csv", "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new: w.writerow(["time", "tag", "method", "n_questions", "median_s", "mean_s", "p95_s", "max_s", "chunks_file", "model", "reranker", "processor", "python"])
        w.writerows(rows)
    print("saved to timing.csv")

if __name__ == "__main__":
    main()

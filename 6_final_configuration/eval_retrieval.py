#!/usr/bin/env python3
"""
eval_retrieval.py -- BM25 retrieval over the chunk file, scored against the labelled questions.

  python eval_retrieval.py --chunks chunks\\chunks_heading_200w.jsonl --questions questions.jsonl --split dev
         [--k1 1.2 --b 0.75 --prefix 0] [--tag name]
  Final run, once, with all settings fixed:  ... --split test --final

Hit rule: a retrieved chunk is a hit when it belongs to a gold document and one of its sections equals a gold
section or lies below it (gold "6" accepts 6.1, 6.2 ...). Questions without section label are scored at
document level. Metrics over questions: Recall@k (k = 1, 3, 5, 10, 20), MRR, nDCG@10 (binary gain), and the
same Recall@k for the document only. 95% confidence intervals: bootstrap over questions (10 000 resamples).
Every run is appended to results.csv; test runs are only allowed with --final and are logged in test_runs.log.
Tokens: lower-case words and numbers; --prefix N cuts every word to its first N letters (crude Danish stemming).
"""
import argparse, csv, json, math, random, re, sys, time
from collections import Counter, defaultdict
from pathlib import Path

try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass

TOKEN = re.compile(r"\w+", re.UNICODE)
KS = (1, 3, 5, 10, 20)

def tokenize(text, prefix=0):
    t = TOKEN.findall(text.casefold())
    return [w[:prefix] for w in t] if prefix else t

class BM25:
    def __init__(self, docs, k1, b):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.len = [len(d) for d in docs]
        self.avg = sum(self.len) / len(self.len)
        df = Counter(w for d in self.tf for w in d)
        n = len(docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}
        self.inv = defaultdict(list)
        for i, d in enumerate(self.tf):
            for w, c in d.items(): self.inv[w].append((i, c))
    def scores(self, q):
        s = defaultdict(float)
        for w in set(q):
            if w not in self.idf: continue
            for i, c in self.inv[w]:
                s[i] += self.idf[w] * c * (self.k1 + 1) / (c + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
        return s

def below(sec, g): return sec == g or sec.startswith(g + ".")

RULE = "overlapped"

def chunk_sections(chunk):
    """Sections a chunk is credited with. Fixed-size chunks can span several sections: rule 'overlapped'
    credits all of them, rule 'majority' only the section holding most of the chunk (subsection_id)."""
    if RULE == "majority" and chunk.get("strategy") == "fixed": return [chunk["subsection_id"].split("#", 1)[1]]
    return [s.split("#", 1)[1] for s in chunk["sections_overlapped"]]

def is_hit(chunk, q):
    if chunk["doc_id"] not in q["doc_ids"]: return False
    if not q["gold_sections"]: return True
    secs = chunk_sections(chunk)
    return any(below(s, g) for s in secs for g in q["gold_sections"])

def ndcg10(rels, total_rel):
    dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rels[:10]))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(10, total_rel)))
    return dcg / ideal if ideal else 0.0

def bootstrap(vals, n=10000, seed=1):
    rnd = random.Random(seed); m = len(vals)
    means = sorted(sum(vals[rnd.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n)]

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chunks", required=True); ap.add_argument("--questions", required=True)
    ap.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    ap.add_argument("--final", action="store_true", help="required for --split test or all")
    ap.add_argument("--k1", type=float, default=1.2); ap.add_argument("--b", type=float, default=0.75)
    ap.add_argument("--prefix", type=int, default=0); ap.add_argument("--tag", default="bm25")
    ap.add_argument("--rule", choices=["overlapped", "majority"], default="overlapped",
                    help="how fixed-size chunks are credited with sections (heading chunks are unaffected)")
    ap.add_argument("--method", choices=["bm25", "dense", "hybrid"], default="bm25",
                    help="bm25 | dense (needs --emb) | hybrid = reciprocal rank fusion of both")
    ap.add_argument("--emb", help="embeddings file made by embed_chunks.py for the same chunk file")
    ap.add_argument("--rrf-k", type=int, default=60, help="constant of the reciprocal rank fusion (hybrid)")
    ap.add_argument("--rerank", help="cross-encoder model that re-orders the top results, e.g. BAAI/bge-reranker-v2-m3")
    ap.add_argument("--rerank-top", type=int, default=30, help="how many first-stage results the reranker re-orders")
    a = ap.parse_args()
    global RULE; RULE = a.rule
    if a.split != "dev" and not a.final: sys.exit("Test questions are scored once, with fixed settings: add --final to run it.")
    chunks = [json.loads(l) for l in open(a.chunks, encoding="utf-8")]
    qs = [json.loads(l) for l in open(a.questions, encoding="utf-8")]
    if a.split != "all": qs = [q for q in qs if q["split"] == a.split]
    bm = BM25([tokenize(c["text"], a.prefix) for c in chunks], a.k1, a.b)
    emb = None
    if a.method in ("dense", "hybrid"):
        if not a.emb: sys.exit("--method dense/hybrid needs --emb <file made by embed_chunks.py>")
        import numpy as np
        z = np.load(a.emb, allow_pickle=False)
        if list(z["chunk_ids"]) != [c["chunk_id"] for c in chunks]:
            sys.exit("The embeddings were made for a different chunk file (chunk ids differ). Run embed_chunks.py on this chunk file.")
        emb_meta = json.loads(str(z["meta"]))
        import hashlib
        sha = hashlib.sha256("\n".join(c["chunk_id"] + "\t" + c["text"] for c in chunks).encode("utf-8")).hexdigest()
        if emb_meta.get("chunks_sha"):
            if emb_meta["chunks_sha"] != sha:
                sys.exit("The embeddings were made from different chunk TEXT (same ids, different text). Run embed_chunks.py on this chunk file.")
        else:
            made_for = re.split(r"[\\/]", emb_meta.get("chunks_file", ""))[-1]
            now_name = re.split(r"[\\/]", a.chunks)[-1]
            if made_for != now_name:
                sys.exit("These embeddings were made for " + (made_for or "an unknown chunk file") + ", not for " + now_name + ". Run embed_chunks.py on this chunk file.")
        qvec = {i: v for i, v in zip(z["q_ids"], z["q_emb"])}
        emb = z["chunk_emb"]
        print("embeddings:", emb_meta.get("model"), "| dim", emb.shape[1], "| encoding time", emb_meta.get("seconds"), "s")

    reranker = None
    if a.rerank:
        from sentence_transformers import CrossEncoder
        reranker = CrossEncoder(a.rerank, max_length=512)
        print("reranker:", a.rerank, "| re-orders the top", a.rerank_top, "first-stage results")
    POOL = max(max(KS), a.rerank_top) if reranker else max(KS)

    def ranked(q):
        base = first_stage(q)
        if not reranker: return base[:max(KS)]
        top = base[:a.rerank_top]
        t0 = time.time()
        s = reranker.predict([(q["question"], chunks[i]["text"]) for i in top], batch_size=4, show_progress_bar=False)
        print(f"  reranked {q['id']}: {len(top)} pairs in {time.time() - t0:.1f} s", flush=True)
        new = [i for _, i in sorted(zip(s, top), key=lambda t: -t[0])]
        return (new + base[a.rerank_top:])[:max(KS)]

    def first_stage(q):
        """indices of the top chunks for question q, best first (before any reranking)"""
        if a.method == "bm25":
            sc = bm.scores(tokenize(q["question"], a.prefix))
            return sorted(sc, key=lambda i: -sc[i])[:POOL]
        ds = emb @ qvec[q["id"]]
        dorder = [int(i) for i in np.argsort(-ds)]
        if a.method == "dense": return dorder[:POOL]
        sc = bm.scores(tokenize(q["question"], a.prefix))
        border = sorted(sc, key=lambda i: -sc[i])
        fused = defaultdict(float)
        for r, i in enumerate(border, 1): fused[i] += 1.0 / (a.rrf_k + r)
        for r, i in enumerate(dorder, 1): fused[i] += 1.0 / (a.rrf_k + r)
        return sorted(fused, key=lambda i: -fused[i])[:POOL]
    rows, per = [], {f"R@{k}": [] for k in KS} | {f"docR@{k}": [] for k in KS} | {"MRR": [], "nDCG@10": []}
    for q in qs:
        order = ranked(q)
        rel = [1 if is_hit(chunks[i], q) else 0 for i in order]
        total_rel = sum(1 for c in chunks if is_hit(c, q))
        drel = [1 if chunks[i]["doc_id"] in q["doc_ids"] else 0 for i in order]
        first = next((r + 1 for r, x in enumerate(rel) if x), None)
        for k in KS:
            per[f"R@{k}"].append(1.0 if any(rel[:k]) else 0.0); per[f"docR@{k}"].append(1.0 if any(drel[:k]) else 0.0)
        per["MRR"].append(1.0 / first if first else 0.0); per["nDCG@10"].append(ndcg10(rel, total_rel))
        top = chunks[order[0]] if order else None
        rows.append([q["id"], q["split"], q["question"][:60], q["gold_raw"], ",".join(q["doc_ids"])[:40], first or "",
                     (top["doc_id"] + "#" + "+".join(chunk_sections(top))) if top else "", total_rel])
    n = len(qs)
    mname = a.method + (f"+rerank:{a.rerank.split('/')[-1]}@{a.rerank_top}" if reranker else "")
    print(f"{a.tag}  split={a.split}  questions={n}  chunks={len(chunks)}  k1={a.k1} b={a.b} prefix={a.prefix} rule={a.rule} method={mname}")
    summary = {}
    for m, v in per.items():
        mean = sum(v) / n; lo, hi = bootstrap(v); summary[m] = (mean, lo, hi)
        print(f"  {m:10s} {mean:.3f}   95% CI [{lo:.3f}, {hi:.3f}]")
    with open(f"per_question_{a.tag}_{a.split}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["id", "split", "question", "gold", "gold_doc", "rank_of_first_hit", "top1_chunk", "n_relevant_chunks"]); w.writerows(rows)
    header = ["time", "tag", "split", "n", "chunks_file", "method", "emb_model", "k1", "b", "prefix", "rule"] + [x for m in per for x in (m, m + "_lo", m + "_hi")]
    rp = Path("results.csv")
    if rp.exists() and rp.read_text(encoding="utf-8").split("\n", 1)[0].strip() != ",".join(header):
        rp.rename(f"results_old_{time.strftime('%H%M%S')}.csv")      # older layout kept, not mixed
    new = not rp.exists()
    with open("results.csv", "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new: w.writerow(header)
        w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), a.tag, a.split, n, Path(a.chunks).name, mname,
                    (emb_meta.get("model") if emb is not None else ""), a.k1, a.b, a.prefix, a.rule] +
                   [round(x, 4) for m in per for x in summary[m]])
    if a.split != "dev":
        with open("test_runs.log", "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} split={a.split} tag={a.tag} chunks={Path(a.chunks).name} k1={a.k1} b={a.b} prefix={a.prefix} rule={a.rule} method={mname} emb={a.emb}\n")

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
export_ranking.py -- stage 2, step 1: run the retriever and SAVE the ranked chunks for every question.

  python export_ranking.py --chunks chunks/chunks_heading_200w_notemplate.jsonl --questions questions.jsonl --split dev \
         --method hybrid --emb emb_f2llm17b.npz --k1 2.0 --b 0.5 --prefix 5 \
         --rerank BAAI/bge-reranker-v2-m3 --rerank-top 30 --tag hybrid_f2llm17b_rerank \
         [--check-against per_question_hybrid_f2llm17b_rerank_dev.csv]

Writes ranking_<tag>_<split>.jsonl: line 1 = settings and hashes ("meta"), then one line per question with the ranked chunks
(positions in the chunk file and ids, best first) and the retrieval time. The generator (generate_answers_v6.py --mode ranking) reads exactly this file, so
the generator sees what the retriever returned and nothing is recomputed. The retrieval logic is a copy of eval_retrieval.py
(same BM25 class, same fusion, same reranker call); --check-against compares the rank of the first correct chunk of every
question with the per_question csv that eval_retrieval.py wrote earlier for the same settings, so a difference cannot go unseen.
Test questions only with --final (logged in test_runs.log). Question embeddings are read from the --emb file (they were
computed there once); their encoding time is therefore not part of "retrieval seconds".
"""
import argparse, csv, hashlib, json, platform, sys, time
from collections import defaultdict
from pathlib import Path
import eval_retrieval as E

VERSION = "export_ranking v1"
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass

def sha_chunks(chunks):
    return hashlib.sha256("\n".join(c["chunk_id"] + "\t" + c["text"] for c in chunks).encode("utf-8")).hexdigest()

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chunks", required=True); ap.add_argument("--questions", required=True)
    ap.add_argument("--split", choices=["dev", "test"], default="dev"); ap.add_argument("--final", action="store_true")
    ap.add_argument("--method", choices=["bm25", "dense", "hybrid"], default="hybrid")
    ap.add_argument("--emb"); ap.add_argument("--k1", type=float, default=2.0); ap.add_argument("--b", type=float, default=0.5)
    ap.add_argument("--prefix", type=int, default=5); ap.add_argument("--rrf-k", type=int, default=60)
    ap.add_argument("--rerank"); ap.add_argument("--rerank-top", type=int, default=30)
    ap.add_argument("--keep", type=int, default=30, help="how many ranked chunks are saved per question")
    ap.add_argument("--tag", required=True); ap.add_argument("--check-against", help="per_question_<tag>_dev.csv of an earlier eval_retrieval.py run")
    a = ap.parse_args()
    print(VERSION, flush=True)
    if a.split != "dev" and not a.final: sys.exit("Test questions are scored once, with fixed settings: add --final to run it.")
    chunks = [json.loads(l) for l in open(a.chunks, encoding="utf-8")]
    ids = [c["chunk_id"] for c in chunks]
    n_dup = len(ids) - len(set(ids))
    if n_dup: print(f"note: {n_dup} chunk id(s) occur twice in the chunk file (documents that share one id); chunks are referred to by position, so this is harmless")
    qs = [q for q in map(json.loads, open(a.questions, encoding="utf-8")) if q["split"] == a.split]
    if not qs: sys.exit(f"no {a.split} questions found")
    sha = sha_chunks(chunks)
    bm = E.BM25([E.tokenize(c["text"], a.prefix) for c in chunks], a.k1, a.b)
    emb, qvec, emb_meta = None, None, {}
    if a.method in ("dense", "hybrid"):
        if not a.emb: sys.exit("--method dense/hybrid needs --emb")
        import numpy as np
        z = np.load(a.emb, allow_pickle=False)
        if list(z["chunk_ids"]) != ids: sys.exit("The embeddings were made for a different chunk file (chunk ids differ).")
        emb_meta = json.loads(str(z["meta"]))
        if emb_meta.get("chunks_sha") != sha: sys.exit("The embeddings were made from different chunk TEXT (hash differs). Run embed again.")
        qvec = {str(i): v for i, v in zip(z["q_ids"], z["q_emb"])}
        missing = [q["id"] for q in qs if q["id"] not in qvec]
        if missing: sys.exit("no question embedding for " + ", ".join(missing))
        emb = z["chunk_emb"]
        print("embeddings:", emb_meta.get("model"), "| dim", emb.shape[1])
    reranker = None
    if a.rerank:
        from sentence_transformers import CrossEncoder
        reranker = CrossEncoder(a.rerank, max_length=512)
        print("reranker:", a.rerank, "| re-orders the top", a.rerank_top)
    POOL = max(20, a.rerank_top, a.keep) if reranker else max(20, a.keep)

    def first_stage(q):                                  # same logic as eval_retrieval.py
        if a.method == "bm25":
            sc = bm.scores(E.tokenize(q["question"], a.prefix))
            return sorted(sc, key=lambda i: -sc[i])[:POOL]
        ds = emb @ qvec[q["id"]]
        dorder = [int(i) for i in np.argsort(-ds)]
        if a.method == "dense": return dorder[:POOL]
        sc = bm.scores(E.tokenize(q["question"], a.prefix))
        border = sorted(sc, key=lambda i: -sc[i])
        fused = defaultdict(float)
        for r, i in enumerate(border, 1): fused[i] += 1.0 / (a.rrf_k + r)
        for r, i in enumerate(dorder, 1): fused[i] += 1.0 / (a.rrf_k + r)
        return sorted(fused, key=lambda i: -fused[i])[:POOL]

    out_path = f"ranking_{a.tag}_{a.split}.jsonl"
    rows, firsts = [], {}
    per = {"R@1": [], "R@3": [], "R@5": [], "R@10": [], "R@20": [], "MRR": []}
    t_all = time.time()
    for q in qs:
        t0 = time.time()
        base = first_stage(q)
        if reranker:
            top = base[:a.rerank_top]
            s = reranker.predict([(q["question"], chunks[i]["text"]) for i in top], batch_size=4, show_progress_bar=False)
            new = [i for _, i in sorted(zip(s, top), key=lambda t: -t[0])]
            order = new + base[a.rerank_top:]
        else:
            order = base
        secs = round(time.time() - t0, 2)
        order = order[:a.keep]
        if not order: sys.exit(f"empty ranking for {q['id']}")
        rows.append({"id": q["id"], "question": q["question"], "ranked_idx": [int(i) for i in order], "ranked": [ids[i] for i in order], "seconds": secs})
        rel = [1 if E.is_hit(chunks[i], q) else 0 for i in order]
        first = next((r + 1 for r, x in enumerate(rel) if x), None); firsts[q["id"]] = first
        for k in (1, 3, 5, 10, 20): per[f"R@{k}"].append(1.0 if any(rel[:k]) else 0.0)
        per["MRR"].append(1.0 / first if first else 0.0)
        print(f"  {q['id']}: first correct chunk at rank {first or '-'} | {secs} s", flush=True)
    meta = {"version": VERSION, "tag": a.tag, "split": a.split, "method": a.method, "k1": a.k1, "b": a.b, "prefix": a.prefix,
            "rrf_k": a.rrf_k, "rerank": a.rerank, "rerank_top": a.rerank_top if a.rerank else None, "keep": a.keep,
            "chunks_file": Path(a.chunks).name, "chunks_sha": sha, "n_chunks": len(chunks), "emb_file": a.emb,
            "emb_model": emb_meta.get("model"), "question_ids": [q["id"] for q in qs],
            "time": time.strftime("%Y-%m-%d %H:%M:%S"), "python": platform.python_version(),
            "mean_retrieval_seconds": round(sum(r["seconds"] for r in rows) / len(rows), 2),
            "max_retrieval_seconds": max(r["seconds"] for r in rows)}
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"meta": meta}, ensure_ascii=False) + "\n")
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n = len(qs)
    print(f"\nwrote {out_path}: {n} {a.split} questions, {a.keep} ranked chunks each; mean {meta['mean_retrieval_seconds']} s, max {meta['max_retrieval_seconds']} s per question")
    for m, v in per.items(): print(f"  {m:6s} {sum(v) / n:.3f}")
    if a.split != "dev":
        with open("test_runs.log", "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} split={a.split} export_ranking tag={a.tag} chunks={Path(a.chunks).name} method={a.method} rerank={a.rerank}\n")
    if a.check_against:
        ref = {r["id"]: r["rank_of_first_hit"] for r in csv.DictReader(open(a.check_against, encoding="utf-8"))}
        bad = []
        for qid, first in firsts.items():
            mine = str(first) if first and first <= 20 else ""       # eval_retrieval.py only looks at the top 20
            if qid not in ref: bad.append((qid, "not in reference file")); continue
            if str(ref[qid]) != mine: bad.append((qid, f"mine {mine or '-'} vs reference {ref[qid] or '-'}"))
        if bad:
            print("\nCHECK FAILED: the ranking differs from the earlier eval_retrieval.py run for", len(bad), "question(s):")
            for b in bad: print("   ", *b)
            sys.exit(2)
        print(f"\nCHECK OK: rank of the first correct chunk is identical to {a.check_against} for all {len(firsts)} questions")

if __name__ == "__main__":
    main()

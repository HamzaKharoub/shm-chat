import json, sys, glob
from pathlib import Path
import eval_retrieval as E
split = sys.argv[1]
f = open(f"ranking_hybrid_f2llm17b_rerank_{split}.jsonl", encoding="utf-8")
meta = json.loads(f.readline())["meta"]
rows = [json.loads(l) for l in f]
questions = {}
for l in open("questions.jsonl", encoding="utf-8"):
    d = json.loads(l); questions[d["id"]] = d
cpath = glob.glob("**/" + meta["chunks_file"], recursive=True)[0]
txt = Path(cpath).read_text(encoding="utf-8")
try:
    chunks = json.loads(txt)
    if isinstance(chunks, dict) and "chunks" in chunks: chunks = chunks["chunks"]
except json.JSONDecodeError:
    chunks = [json.loads(l) for l in txt.splitlines() if l.strip()]
from sentence_transformers import CrossEncoder
ce = CrossEncoder("BAAI/bge-reranker-v2-m3", max_length=512)
res = []
for r in rows:
    q = questions[r["id"]]
    idx = [int(i) for i in r["ranked_idx"][:30]]
    ids = r["ranked"][:30] if isinstance(r["ranked"], list) else eval(r["ranked"])[:30]
    docs = [str(x).split("|")[0] for x in ids]
    s = [float(x) for x in ce.predict([(q["question"], chunks[i]["text"]) for i in idx], batch_size=4, show_progress_bar=False)]
    gold = set(q["doc_ids"])
    rest = [s[k] for k in range(len(s)) if docs[k] not in gold]
    ans = max(s)
    rem = max(rest) if rest else None
    res.append((r["id"], round(ans, 4), None if rem is None else round(rem, 4), len(rest)))
    print(res[-1], flush=True)
pairs = [(a, b) for (_, a, b, _) in res if b is not None]
print("answerable top scores :", sorted(a for a, _ in pairs))
print("removed-doc top scores:", sorted(b for _, b in pairs))
below = sum(1 for a, b in pairs for a2, b2 in pairs if b2 < a)
print("share of (removed, answerable) pairs where removed < answerable:", round(below / (len(pairs) ** 2), 3))

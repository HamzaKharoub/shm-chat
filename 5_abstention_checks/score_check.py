import json, sys, glob, csv
from pathlib import Path
import eval_retrieval as E

split = sys.argv[1]
rank_file = f"ranking_hybrid_f2llm17b_rerank_{split}.jsonl"
f = open(rank_file, encoding="utf-8")
meta = json.loads(f.readline())["meta"]
print("meta:", {k: (v if len(str(v)) < 90 else str(v)[:90] + "...") for k, v in meta.items()})
rows = [json.loads(l) for l in f]
questions = {}
for l in open("questions.jsonl", encoding="utf-8"):
    d = json.loads(l); questions[d["id"]] = d

cname = None
for v in meta.values():
    if isinstance(v, str) and "chunk" in v.lower() and v.lower().endswith((".json", ".jsonl")):
        cname = Path(v).name
if cname is None:
    print("No chunks file name in meta. Pass it as 2nd argument."); cname = sys.argv[2]
hits_found = glob.glob(f"**/{cname}", recursive=True)
cpath = hits_found[0]
print("chunks file:", cpath)
txt = Path(cpath).read_text(encoding="utf-8")
try:
    chunks = json.loads(txt)
    if isinstance(chunks, dict) and "chunks" in chunks: chunks = chunks["chunks"]
except json.JSONDecodeError:
    chunks = [json.loads(l) for l in txt.splitlines() if l.strip()]

from sentence_transformers import CrossEncoder
ce = CrossEncoder("BAAI/bge-reranker-v2-m3", max_length=512)

out = []
for r in rows:
    q = questions[r["id"]]
    idx = [int(i) for i in r["ranked_idx"][:30]]
    s = [float(x) for x in ce.predict([(q["question"], chunks[i]["text"]) for i in idx], batch_size=4, show_progress_bar=False)]
    hits = [bool(E.is_hit(chunks[i], q)) for i in idx]
    first = next((k + 1 for k, h in enumerate(hits) if h), None)
    in_top3 = any(hits[:3])
    ordered = all(s[k] >= s[k + 1] - 1e-4 for k in range(len(s) - 1))
    out.append([r["id"], split, round(s[0], 4), round(s[1], 4), round(s[2], 4), first, int(in_top3), int(ordered)])
    print(out[-1], flush=True)

with open(f"score_check_{split}.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh); w.writerow(["id", "split", "score1", "score2", "score3", "first_hit_rank", "hit_in_top3", "scores_in_saved_order"]); w.writerows(out)
print("written score_check_%s.csv" % split)

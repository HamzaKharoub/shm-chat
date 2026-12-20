"""Which chunk file does an embedding file belong to?
Usage: python check_emb.py emb_e5large.npz chunks"""
import sys, json, glob, os
import numpy as np

emb_path, chunk_dir = sys.argv[1], sys.argv[2]
z = np.load(emb_path, allow_pickle=True)
ids = [str(x) for x in z["chunk_ids"]]
meta = json.loads(str(z["meta"]))
print("embedding file:", emb_path)
print("  chunks embedded:", len(ids))
for k in ("model", "query_prefix", "passage_prefix", "max_seq_len", "seconds"):
    print("  ", k, "=", meta.get(k))
print("  first id:", ids[0])
print()
emb = set(ids)
for f in sorted(glob.glob(os.path.join(chunk_dir, "chunks_*.jsonl"))):
    cid = [json.loads(l)["chunk_id"] for l in open(f, encoding="utf-8")]
    same = len(emb & set(cid))
    print(f"{os.path.basename(f):45s} chunks={len(cid):4d}  ids in common={same:4d}",
          " <== MATCH" if same == len(cid) == len(ids) else "")

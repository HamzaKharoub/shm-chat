"""How long are the chunks in tokens, compared with the limit of the embedding model?
Usage: python check_tokens.py --chunks chunks\\chunks_heading_200w_notemplate.jsonl --model intfloat/multilingual-e5-large --prefix "passage: " [--limit 512]
Text beyond the limit is cut off by the model and is not embedded."""
import argparse, json, statistics
from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--chunks", required=True); ap.add_argument("--model", required=True)
ap.add_argument("--prefix", default=""); ap.add_argument("--limit", type=int, default=512)
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(a.model)
chunks = [json.loads(l) for l in open(a.chunks, encoding="utf-8")]
n = sorted(len(tok(a.prefix + c["text"])["input_ids"]) for c in chunks)
over = [c["chunk_id"] for c in chunks if len(tok(a.prefix + c["text"])["input_ids"]) > a.limit]
print(f"model {a.model}: {len(n)} chunks")
print(f"  tokens: median {statistics.median(n):.0f}  p95 {n[int(.95 * len(n))]}  max {n[-1]}")
print(f"  chunks above {a.limit} tokens: {len(over)}")
for i in over[:10]: print("   ", i)
